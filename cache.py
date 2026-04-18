import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple
from dataclasses import dataclass, field
import heapq


@dataclass(order=True)
class CacheItem:
    """缓存项数据结构"""
    expire_at: float = field(compare=True)  # 用于堆排序的主键
    key: str = field(compare=True)  # 用于次要排序，确保稳定性
    value: Any = field(compare=False)


class Call:
    """封装单个调用的状态"""
    
    def __init__(self):
        self.event = threading.Event()
        self.result: Any = None
        self.exc: Optional[Exception] = None
        self.done: bool = False


class Singleflight:
    """Singleflight模式实现，防止缓存击穿"""
    
    def __init__(self):
        self._calls: Dict[str, Call] = {}
        self._lock = threading.Lock()
    
    def do(self, key: str, fn: Callable[[], Any]) -> Tuple[Any, bool]:
        """
        执行函数，确保同一时间只有一个请求执行该key的函数
        
        Args:
            key: 缓存键
            fn: 回源函数
            
        Returns:
            (结果, 是否是实际执行的调用)
        """
        with self._lock:
            if key in self._calls:
                # 已有正在执行的调用，获取Call对象引用
                call = self._calls[key]
                is_actual = False
            else:
                # 没有正在执行的调用，创建新的Call
                call = Call()
                self._calls[key] = call
                is_actual = True
        
        # 释放锁，执行或等待
        if is_actual:
            # 实际执行函数
            try:
                call.result = fn()
            except Exception as e:
                call.exc = e
            finally:
                call.done = True
                call.event.set()
                # 延迟清理：从字典中移除（注意：这时候可能还有线程在等待这个call对象）
                # 但没关系，因为那些线程已经持有了call的引用
                with self._lock:
                    if key in self._calls and self._calls[key] is call:
                        del self._calls[key]
            
            if call.exc is not None:
                raise call.exc
            return call.result, True
        else:
            # 等待结果
            call.event.wait()
            if call.exc is not None:
                raise call.exc
            return call.result, False


class TTLCache:
    """带TTL的线程安全内存缓存系统"""
    
    def __init__(self, default_ttl: float = 60.0, cleanup_interval: float = 5.0):
        """
        初始化缓存
        
        Args:
            default_ttl: 默认过期时间（秒）
            cleanup_interval: 后台清理线程的检查间隔（秒）
        """
        self._cache: Dict[str, CacheItem] = {}
        self._lock = threading.RLock()
        self._default_ttl = default_ttl
        self._singleflight = Singleflight()
        
        # 过期清理相关
        self._expiration_heap: list = []  # 最小堆，按过期时间排序
        self._cleanup_thread: Optional[threading.Thread] = None
        self._cleanup_interval = cleanup_interval
        self._stop_cleanup = threading.Event()
        self._start_cleanup_thread()
    
    def _start_cleanup_thread(self):
        """启动后台清理线程"""
        if self._cleanup_thread is None or not self._cleanup_thread.is_alive():
            self._stop_cleanup.clear()
            self._cleanup_thread = threading.Thread(
                target=self._cleanup_loop,
                daemon=True,
                name="cache-cleanup"
            )
            self._cleanup_thread.start()
    
    def _cleanup_loop(self):
        """后台清理循环"""
        while not self._stop_cleanup.wait(self._cleanup_interval):
            self._cleanup_expired()
    
    def _cleanup_expired(self):
        """清理过期的缓存项"""
        now = time.time()
        with self._lock:
            # 从堆中获取已过期的项
            while self._expiration_heap:
                # 检查堆顶元素是否过期
                earliest = self._expiration_heap[0]
                if earliest.expire_at > now:
                    break  # 堆顶元素未过期，后面的也都未过期
                
                # 弹出已过期的元素
                expired_item = heapq.heappop(self._expiration_heap)
                
                # 检查缓存中是否存在该键，且值相同（防止已被更新）
                if (expired_item.key in self._cache and 
                    self._cache[expired_item.key].value == expired_item.value):
                    del self._cache[expired_item.key]
    
    def set(self, key: str, value: Any, ttl: Optional[float] = None):
        """
        设置缓存项
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），如果为None则使用默认值
        """
        if ttl is None:
            ttl = self._default_ttl
        
        expire_at = time.time() + ttl
        item = CacheItem(expire_at=expire_at, key=key, value=value)
        
        with self._lock:
            self._cache[key] = item
            # 将新项添加到堆中（注意：旧的项会留在堆中，清理时会处理）
            heapq.heappush(self._expiration_heap, item)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取缓存项（不包含缓存击穿保护）
        
        Args:
            key: 缓存键
            default: 默认值，如果键不存在或已过期则返回该值
            
        Returns:
            缓存值或默认值
        """
        with self._lock:
            if key not in self._cache:
                return default
            
            item = self._cache[key]
            if time.time() > item.expire_at:
                # 已过期，删除并返回默认值
                del self._cache[key]
                return default
            
            return item.value
    
    def get_or_set(
        self, 
        key: str, 
        loader: Callable[[], Any], 
        ttl: Optional[float] = None
    ) -> Any:
        """
        获取缓存值，如果不存在或已过期则使用loader加载并缓存（包含缓存击穿保护）
        
        Args:
            key: 缓存键
            loader: 回源函数，当缓存不存在或过期时调用
            ttl: 过期时间（秒）
            
        Returns:
            缓存值或loader返回的值
        """
        # 先尝试快速获取（不通过singleflight）
        with self._lock:
            if key in self._cache:
                item = self._cache[key]
                if time.time() <= item.expire_at:
                    return item.value
        
        # 缓存不存在或已过期，使用singleflight防止缓存击穿
        def load_and_cache():
            # 再次检查（可能其他协程已经加载完成）
            with self._lock:
                if key in self._cache:
                    item = self._cache[key]
                    if time.time() <= item.expire_at:
                        return item.value
            
            # 执行回源函数
            value = loader()
            
            # 缓存结果
            self.set(key, value, ttl)
            return value
        
        # 使用singleflight确保只有一个请求执行回源函数
        result, _ = self._singleflight.do(key, load_and_cache)
        return result
    
    def delete(self, key: str) -> bool:
        """
        删除缓存项
        
        Args:
            key: 缓存键
            
        Returns:
            是否存在并删除了该键
        """
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def clear(self):
        """清空所有缓存"""
        with self._lock:
            self._cache.clear()
            self._expiration_heap.clear()
    
    def __contains__(self, key: str) -> bool:
        """检查键是否存在且未过期"""
        with self._lock:
            if key not in self._cache:
                return False
            item = self._cache[key]
            if time.time() > item.expire_at:
                del self._cache[key]
                return False
            return True
    
    def __len__(self) -> int:
        """获取缓存中有效项的数量"""
        # 先清理过期项
        self._cleanup_expired()
        with self._lock:
            return len(self._cache)
    
    def stop(self):
        """停止后台清理线程"""
        if self._cleanup_thread and self._cleanup_thread.is_alive():
            self._stop_cleanup.set()
            self._cleanup_thread.join(timeout=2.0)
