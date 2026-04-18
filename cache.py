import threading
import time
import uuid
import concurrent.futures
from typing import Any, Callable, Dict, Optional, Tuple, Type, Union, Sequence
from dataclasses import dataclass, field
from enum import Enum
import heapq
import logging
from collections import OrderedDict


logger = logging.getLogger(__name__)


SYSTEM_EXCEPTIONS: Tuple[Type[BaseException], ...] = (
    KeyboardInterrupt,
    SystemExit,
    GeneratorExit,
    MemoryError,
    RecursionError,
)
"""系统级异常，不应被重试机制捕获"""


class CacheException(Exception):
    """缓存异常基类"""
    pass


class LoaderTimeoutError(CacheException):
    """回源函数超时异常"""
    pass


class LoaderFailedError(CacheException):
    """回源函数执行失败异常"""
    pass


class FallbackStrategy(Enum):
    """降级策略枚举"""
    RETURN_NONE = "return_none"
    RETURN_DEFAULT = "return_default"
    RETURN_STALE = "return_stale"
    RAISE_EXCEPTION = "raise_exception"


@dataclass(order=True)
class HeapEntry:
    """堆中的条目，仅用于过期排序"""
    expire_at: float = field(compare=True)
    key: str = field(compare=True)
    generation: int = field(compare=True)


@dataclass
class CacheEntry:
    """缓存条目，存储在主字典中"""
    value: Any
    expire_at: float
    generation: int
    is_stale: bool = False


@dataclass
class Metrics:
    """缓存监控指标"""
    hit_count: int = 0
    miss_count: int = 0
    load_success_count: int = 0
    load_failure_count: int = 0
    expiration_cleanup_count: int = 0
    heap_compaction_count: int = 0
    
    @property
    def total_requests(self) -> int:
        return self.hit_count + self.miss_count
    
    @property
    def hit_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.hit_count / self.total_requests
    
    @property
    def load_success_rate(self) -> float:
        total = self.load_success_count + self.load_failure_count
        if total == 0:
            return 1.0
        return self.load_success_count / total


@dataclass
class RetryConfig:
    """重试配置"""
    max_attempts: int = 3
    retry_delay: float = 0.1  # 秒
    exponential_backoff: bool = True
    backoff_multiplier: float = 2.0
    retry_exceptions: Tuple[Type[Exception], ...] = (Exception,)


@dataclass
class LoaderConfig:
    """回源函数配置"""
    timeout: Optional[float] = None  # 秒，None表示无超时
    retry_config: Optional[RetryConfig] = None
    fallback_strategy: FallbackStrategy = FallbackStrategy.RAISE_EXCEPTION
    fallback_value: Any = None
    allow_stale: bool = False  # 是否允许返回过期值作为降级


class Call:
    """封装单个Singleflight调用的状态"""
    
    def __init__(self, key: str):
        self.key = key
        self.event = threading.Event()
        self.result: Any = None
        self.exc: Optional[Exception] = None
        self.done: bool = False
        self.callers: int = 0  # 等待此调用的请求数


class SingleflightShutdownError(CacheException):
    """Singleflight已关闭异常"""
    pass


class Singleflight:
    """
    增强版Singleflight模式实现
    支持：超时控制、上下文传递、调用统计、优雅关闭
    """
    
    def __init__(self, max_workers: int = 10):
        """
        初始化Singleflight
        
        Args:
            max_workers: 线程池最大工作线程数
        """
        self._calls: Dict[str, Call] = {}
        self._lock = threading.Lock()
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._max_workers = max_workers
        self._executor_lock = threading.Lock()
        
        self._is_shutting_down: bool = False
        self._shutdown_lock = threading.Lock()
        self._all_done_event = threading.Event()
        self._all_done_event.set()
    
    def _check_shutdown(self):
        """检查是否已关闭，如果已关闭则抛出异常"""
        with self._shutdown_lock:
            if self._is_shutting_down:
                raise SingleflightShutdownError("Singleflight已关闭，不接受新请求")
    
    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """获取或创建线程池（懒加载）"""
        with self._executor_lock:
            if self._executor is None or self._executor._shutdown:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="singleflight"
                )
            return self._executor
    
    def _update_all_done_event(self):
        """更新 all_done_event 状态"""
        with self._lock:
            if len(self._calls) == 0 and self._all_done_event.is_set():
                self._all_done_event.set()
            elif len(self._calls) > 0:
                self._all_done_event.clear()
    
    def do(
        self, 
        key: str, 
        fn: Callable[[], Any],
        timeout: Optional[float] = None,
    ) -> Tuple[Any, bool]:
        """
        执行函数，确保同一时间只有一个请求执行该key的函数
        
        Args:
            key: 缓存键
            fn: 回源函数
            timeout: 超时时间（秒），None表示无超时
            
        Returns:
            (结果, 是否是实际执行的调用)
            
        Raises:
            SingleflightShutdownError: 已关闭不接受新请求
            LoaderTimeoutError: 等待超时
            Exception: 回源函数抛出的异常
        """
        self._check_shutdown()
        
        with self._lock:
            if key in self._calls:
                # 已有正在执行的调用，加入等待
                call = self._calls[key]
                call.callers += 1
                is_actual = False
            else:
                # 没有正在执行的调用，创建新的Call
                call = Call(key)
                call.callers = 1
                self._calls[key] = call
                is_actual = True
                self._all_done_event.clear()
        
        if is_actual:
            # 实际执行函数
            try:
                if timeout is None:
                    # 无超时，直接执行
                    call.result = fn()
                else:
                    # 有超时，使用复用的线程池执行
                    executor = self._get_executor()
                    future = executor.submit(fn)
                    try:
                        call.result = future.result(timeout=timeout)
                    except concurrent.futures.TimeoutError:
                        call.exc = LoaderTimeoutError(
                            f"回源函数执行超时，key={key}, timeout={timeout}s"
                        )
                        future.cancel()
            except Exception as e:
                if call.exc is None:
                    call.exc = e
            finally:
                call.done = True
                call.event.set()
                # 从字典中移除（所有等待者已持有引用）
                with self._lock:
                    if key in self._calls and self._calls[key] is call:
                        del self._calls[key]
                    if len(self._calls) == 0:
                        self._all_done_event.set()
            
            if call.exc is not None:
                raise call.exc
            return call.result, True
        else:
            # 等待结果
            if timeout is None:
                call.event.wait()
            else:
                if not call.event.wait(timeout=timeout):
                    # 超时，减少等待计数
                    with self._lock:
                        call.callers -= 1
                    raise LoaderTimeoutError(
                        f"等待回源结果超时，key={key}, timeout={timeout}s"
                    )
            
            if call.exc is not None:
                raise call.exc
            return call.result, False
    
    def active_call_count(self) -> int:
        """获取当前活跃的调用数量"""
        with self._lock:
            return len(self._calls)
    
    def is_shutting_down(self) -> bool:
        """检查是否正在关闭"""
        with self._shutdown_lock:
            return self._is_shutting_down
    
    def shutdown(self, timeout: Optional[float] = None) -> bool:
        """
        优雅关闭Singleflight
        
        1. 标记不接受新请求
        2. 等待正在执行的任务完成（或超时）
        3. 关闭线程池
        
        Args:
            timeout: 等待完成的超时时间（秒），None表示无限等待
            
        Returns:
            True: 所有任务优雅完成
            False: 超时后强制关闭
        """
        with self._shutdown_lock:
            if self._is_shutting_down:
                return True
            self._is_shutting_down = True
        
        logger.debug("Singleflight开始优雅关闭...")
        
        gracefully_closed = True
        
        if timeout is None:
            # 无限等待
            self._all_done_event.wait()
        else:
            # 等待指定时间
            if not self._all_done_event.wait(timeout=timeout):
                gracefully_closed = False
                logger.warning(f"Singleflight关闭超时({timeout}s)，强制关闭")
        
        # 关闭线程池
        with self._executor_lock:
            if self._executor is not None and not self._executor._shutdown:
                if gracefully_closed:
                    self._executor.shutdown(wait=True)
                else:
                    self._executor.shutdown(wait=False)
                self._executor = None
        
        if gracefully_closed:
            logger.debug("Singleflight优雅关闭完成")
        else:
            logger.debug("Singleflight强制关闭完成")
        
        return gracefully_closed


class TTLCache:
    """
    增强版带TTL的线程安全内存缓存系统
    
    特性：
    1. 基于版本号的堆管理，避免内存泄漏
    2. 清理与查询解耦：查询无副作用
    3. 支持异常重试和多种降级策略
    4. 完善的监控指标
    5. 增强版Singleflight，支持超时控制
    """
    
    def __init__(
        self, 
        default_ttl: float = 60.0, 
        cleanup_interval: float = 5.0,
        max_size: Optional[int] = None,
        heap_compaction_threshold: float = 2.0,
        stale_cache_max_size: int = 1000,
        singleflight_max_workers: int = 10,
    ):
        """
        初始化缓存
        
        Args:
            default_ttl: 默认过期时间（秒）
            cleanup_interval: 后台清理线程的检查间隔（秒）
            max_size: 最大缓存条目数，None表示无限制
            heap_compaction_threshold: 堆压缩阈值（无效项/有效项的比例）
            stale_cache_max_size: stale缓存的最大条目数，超过时LRU淘汰
            singleflight_max_workers: Singleflight线程池最大工作线程数
        """
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()
        self._default_ttl = default_ttl
        self._max_size = max_size
        self._heap_compaction_threshold = heap_compaction_threshold
        self._stale_cache_max_size = stale_cache_max_size
        
        # 版本号生成器，用于标记缓存项版本
        self._generation: int = 0
        self._generation_lock = threading.Lock()
        
        # 过期堆管理
        self._expiration_heap: list = []  # list[HeapEntry]
        
        # 监控指标
        self._metrics = Metrics()
        self._metrics_lock = threading.Lock()
        
        # Singleflight实例
        self._singleflight = Singleflight(max_workers=singleflight_max_workers)
        
        # 后台清理线程
        self._cleanup_thread: Optional[threading.Thread] = None
        self._cleanup_interval = cleanup_interval
        self._stop_cleanup = threading.Event()
        self._start_cleanup_thread()
        
        # 用于存储过期值（降级时使用）- OrderedDict实现LRU
        self._stale_cache: OrderedDict = OrderedDict()
    
    def _next_generation(self) -> int:
        """生成下一个版本号"""
        with self._generation_lock:
            self._generation += 1
            return self._generation
    
    def _record_metric(self, metric_name: str, increment: int = 1):
        """记录监控指标"""
        with self._metrics_lock:
            if hasattr(self._metrics, metric_name):
                current = getattr(self._metrics, metric_name)
                setattr(self._metrics, metric_name, current + increment)
    
    def _add_to_stale_cache(self, key: str, value: Any):
        """
        添加值到stale_cache，带LRU淘汰
        
        必须在持有锁的情况下调用
        """
        if value is None:
            return
        
        # 如果key已存在，先删除（重新插入会移到末尾）
        if key in self._stale_cache:
            del self._stale_cache[key]
        
        # 添加到末尾（最新）
        self._stale_cache[key] = value
        
        # 检查是否超过容量，超过则淘汰最老的（开头）
        while len(self._stale_cache) > self._stale_cache_max_size:
            self._stale_cache.popitem(last=False)
    
    def _get_from_stale_cache(self, key: str) -> Optional[Any]:
        """
        从stale_cache获取值，访问时移到末尾（LRU）
        
        必须在持有锁的情况下调用
        """
        if key not in self._stale_cache:
            return None
        
        # 获取值并移到末尾（表示最近使用）
        value = self._stale_cache.pop(key)
        self._stale_cache[key] = value
        return value
    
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
            try:
                self._cleanup_expired()
            except Exception as e:
                logger.error(f"缓存清理异常: {e}")
    
    def _cleanup_expired(self):
        """
        清理过期的缓存项
        此方法由后台线程调用，与查询操作完全解耦
        """
        now = time.time()
        cleaned_count = 0
        
        with self._lock:
            # 从堆中获取已过期的项
            while self._expiration_heap:
                # 检查堆顶元素是否过期
                heap_entry = self._expiration_heap[0]
                if heap_entry.expire_at > now:
                    break  # 堆顶元素未过期，后面的也都未过期
                
                # 弹出已过期的元素
                heapq.heappop(self._expiration_heap)
                
                # 检查缓存中是否存在该键，且版本号匹配
                if heap_entry.key in self._cache:
                    cache_entry = self._cache[heap_entry.key]
                    if cache_entry.generation == heap_entry.generation:
                        # 版本号匹配，确实已过期
                        # 保存到stale_cache用于降级（带LRU淘汰）
                        self._add_to_stale_cache(heap_entry.key, cache_entry.value)
                        # 从主缓存删除
                        del self._cache[heap_entry.key]
                        cleaned_count += 1
            
            # 检查是否需要压缩堆（当无效项过多时）
            self._maybe_compact_heap()
        
        if cleaned_count > 0:
            self._record_metric('expiration_cleanup_count', cleaned_count)
            logger.debug(f"清理了 {cleaned_count} 个过期缓存项")
    
    def _maybe_compact_heap(self):
        """
        当堆中无效项过多时，压缩堆
        必须在持有锁的情况下调用
        """
        if not self._expiration_heap:
            return
        
        # 计算有效项数量
        valid_count = len(self._cache)
        heap_size = len(self._expiration_heap)
        
        # 如果堆大小超过有效项的 threshold 倍，则压缩
        if heap_size > valid_count * self._heap_compaction_threshold and heap_size > 100:
            logger.debug(f"开始压缩堆，当前大小: {heap_size}, 有效项: {valid_count}")
            
            # 重建堆，只保留有效的条目
            new_heap: list = []
            now = time.time()
            
            for key, entry in self._cache.items():
                if entry.expire_at > now:
                    heap_entry = HeapEntry(
                        expire_at=entry.expire_at,
                        key=key,
                        generation=entry.generation
                    )
                    new_heap.append(heap_entry)
            
            heapq.heapify(new_heap)
            self._expiration_heap = new_heap
            
            self._record_metric('heap_compaction_count')
            logger.debug(f"堆压缩完成，新大小: {len(new_heap)}")
    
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
        generation = self._next_generation()
        
        with self._lock:
            # 检查是否需要淘汰（如果有大小限制）
            if self._max_size is not None and key not in self._cache:
                if len(self._cache) >= self._max_size:
                    # 简单的LRU替代：淘汰最早过期的
                    self._evict_one()
            
            # 创建新的缓存条目
            cache_entry = CacheEntry(
                value=value,
                expire_at=expire_at,
                generation=generation
            )
            self._cache[key] = cache_entry
            
            # 将新条目添加到堆中
            heap_entry = HeapEntry(
                expire_at=expire_at,
                key=key,
                generation=generation
            )
            heapq.heappush(self._expiration_heap, heap_entry)
            
            # 从stale_cache中移除（如果有）
            if key in self._stale_cache:
                del self._stale_cache[key]
    
    def _evict_one(self):
        """
        淘汰一个缓存项
        必须在持有锁的情况下调用
        """
        if not self._cache:
            return
        
        now = time.time()
        
        # 尝试从堆中找到最早过期的有效项
        while self._expiration_heap:
            heap_entry = self._expiration_heap[0]
            if heap_entry.key in self._cache:
                cache_entry = self._cache[heap_entry.key]
                if cache_entry.generation == heap_entry.generation:
                    # 找到有效项，淘汰它
                    self._add_to_stale_cache(heap_entry.key, cache_entry.value)
                    del self._cache[heap_entry.key]
                    heapq.heappop(self._expiration_heap)
                    return
            
            # 无效的堆项，弹出
            heapq.heappop(self._expiration_heap)
        
        # 如果堆为空，随机删除一个
        if self._cache:
            key = next(iter(self._cache.keys()))
            entry = self._cache[key]
            self._add_to_stale_cache(key, entry.value)
            del self._cache[key]
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取缓存项（纯读取，无副作用）
        
        注意：此方法不会删除过期项，只返回None或default
        如果需要自动加载，请使用 get_or_set
        
        Args:
            key: 缓存键
            default: 默认值
            
        Returns:
            缓存值（如果存在且未过期），否则返回default
        """
        with self._lock:
            if key not in self._cache:
                self._record_metric('miss_count')
                return default
            
            entry = self._cache[key]
            now = time.time()
            
            if entry.expire_at <= now:
                # 已过期，但不删除（由后台线程处理）
                self._record_metric('miss_count')
                return default
            
            # 未过期，命中
            self._record_metric('hit_count')
            return entry.value
    
    def _execute_with_retry(
        self,
        fn: Callable[[], Any],
        config: LoaderConfig
    ) -> Any:
        """
        带重试机制执行函数
        
        注意：系统级异常（KeyboardInterrupt、SystemExit等）不会被重试，会立即抛出
        """
        retry_config = config.retry_config or RetryConfig(max_attempts=1)
        last_exception: Optional[Exception] = None
        
        for attempt in range(retry_config.max_attempts):
            try:
                return fn()
            except SYSTEM_EXCEPTIONS:
                # 系统级异常，立即重新抛出，不重试
                raise
            except Exception as e:
                last_exception = e
                
                # 检查是否应该重试
                if not isinstance(e, retry_config.retry_exceptions):
                    break
                
                if attempt >= retry_config.max_attempts - 1:
                    break
                
                # 计算等待时间
                if retry_config.exponential_backoff:
                    delay = retry_config.retry_delay * (retry_config.backoff_multiplier ** attempt)
                else:
                    delay = retry_config.retry_delay
                
                time.sleep(delay)
        
        # 所有重试都失败了
        if last_exception is not None:
            raise last_exception
        
        # 理论上不会到这里
        raise LoaderFailedError("执行失败但没有异常")
    
    def get_or_set(
        self, 
        key: str, 
        loader: Callable[[], Any], 
        ttl: Optional[float] = None,
        config: Optional[LoaderConfig] = None,
    ) -> Any:
        """
        获取缓存值，如果不存在或已过期则使用loader加载并缓存
        
        包含完整的缓存击穿保护、重试机制和降级策略
        
        Args:
            key: 缓存键
            loader: 回源函数
            ttl: 过期时间（秒）
            config: 加载配置（超时、重试、降级策略等）
            
        Returns:
            缓存值或loader返回的值或降级值
        """
        if config is None:
            config = LoaderConfig()
        
        # 先尝试快速获取（纯读取）
        with self._lock:
            if key in self._cache:
                entry = self._cache[key]
                if time.time() <= entry.expire_at:
                    self._record_metric('hit_count')
                    return entry.value
        
        # 缓存不存在或已过期，需要加载
        self._record_metric('miss_count')
        
        def load_with_retry() -> Any:
            """封装加载逻辑：带重试、带双重检查"""
            # 双重检查：可能其他线程已经加载完成
            with self._lock:
                if key in self._cache:
                    entry = self._cache[key]
                    if time.time() <= entry.expire_at:
                        return entry.value
            
            # 执行回源函数（带重试）
            try:
                value = self._execute_with_retry(loader, config)
                self._record_metric('load_success_count')
            except Exception as e:
                self._record_metric('load_failure_count')
                
                # 应用降级策略
                if config.fallback_strategy == FallbackStrategy.RETURN_NONE:
                    return None
                elif config.fallback_strategy == FallbackStrategy.RETURN_DEFAULT:
                    return config.fallback_value
                elif config.fallback_strategy == FallbackStrategy.RETURN_STALE:
                    with self._lock:
                        stale_value = self._get_from_stale_cache(key)
                        if stale_value is not None:
                            return stale_value
                    return config.fallback_value
                elif config.fallback_strategy == FallbackStrategy.RAISE_EXCEPTION:
                    if isinstance(e, LoaderTimeoutError):
                        raise
                    raise LoaderFailedError(f"回源函数执行失败: {e}") from e
            
            # 缓存结果
            self.set(key, value, ttl)
            return value
        
        # 使用Singleflight确保只有一个请求执行回源函数
        try:
            result, _ = self._singleflight.do(
                key, 
                load_with_retry,
                timeout=config.timeout
            )
            return result
        except LoaderTimeoutError:
            # 超时降级
            if config.fallback_strategy == FallbackStrategy.RETURN_NONE:
                return None
            elif config.fallback_strategy == FallbackStrategy.RETURN_DEFAULT:
                return config.fallback_value
            elif config.fallback_strategy == FallbackStrategy.RETURN_STALE:
                with self._lock:
                    stale_value = self._get_from_stale_cache(key)
                    if stale_value is not None:
                        return stale_value
                return config.fallback_value
            else:
                raise
    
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
                # 保存到stale_cache（带LRU淘汰）
                entry = self._cache[key]
                self._add_to_stale_cache(key, entry.value)
                # 从主缓存删除
                del self._cache[key]
                # 注意：堆中的旧项会在清理时被忽略
                return True
            return False
    
    def clear(self):
        """清空所有缓存"""
        with self._lock:
            # 清空所有缓存（包括stale_cache，避免垃圾堆积）
            self._cache.clear()
            self._expiration_heap.clear()
            self._stale_cache.clear()
    
    def __contains__(self, key: str) -> bool:
        """
        检查键是否存在且未过期（纯读取，无副作用）
        
        注意：即使返回False，key可能已过期但仍在缓存中（等待后台清理）
        """
        with self._lock:
            if key not in self._cache:
                return False
            entry = self._cache[key]
            return time.time() <= entry.expire_at
    
    def __len__(self) -> int:
        """
        获取缓存中有效项的数量（纯读取）
        
        注意：可能包含已过期但未被清理的项
        """
        with self._lock:
            return len(self._cache)
    
    def get_metrics(self) -> Metrics:
        """获取监控指标（副本）"""
        with self._metrics_lock:
            from copy import copy
            return copy(self._metrics)
    
    def reset_metrics(self):
        """重置监控指标"""
        with self._metrics_lock:
            self._metrics = Metrics()
    
    def stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        metrics = self.get_metrics()
        with self._lock:
            return {
                "size": len(self._cache),
                "heap_size": len(self._expiration_heap),
                "stale_cache_size": len(self._stale_cache),
                "active_singleflight_calls": self._singleflight.active_call_count(),
                "metrics": {
                    "hit_count": metrics.hit_count,
                    "miss_count": metrics.miss_count,
                    "hit_rate": metrics.hit_rate,
                    "load_success_count": metrics.load_success_count,
                    "load_failure_count": metrics.load_failure_count,
                    "load_success_rate": metrics.load_success_rate,
                    "expiration_cleanup_count": metrics.expiration_cleanup_count,
                    "heap_compaction_count": metrics.heap_compaction_count,
                }
            }
    
    def stop(self, shutdown_timeout: Optional[float] = 5.0) -> bool:
        """
        停止缓存系统
        
        Args:
            shutdown_timeout: Singleflight优雅关闭的超时时间（秒），None表示无限等待
            
        Returns:
            True: 所有任务优雅完成
            False: 超时后强制关闭
        """
        # 停止后台清理线程
        if self._cleanup_thread and self._cleanup_thread.is_alive():
            self._stop_cleanup.set()
            self._cleanup_thread.join(timeout=2.0)
        
        # 优雅关闭Singleflight线程池
        gracefully_closed = self._singleflight.shutdown(timeout=shutdown_timeout)
        
        return gracefully_closed
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False
