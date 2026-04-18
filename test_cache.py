import threading
import time
import unittest
from cache import TTLCache, Singleflight


class TestSingleflight(unittest.TestCase):
    """测试Singleflight模式"""
    
    def test_singleflight_basic(self):
        """测试基本的Singleflight功能"""
        sf = Singleflight()
        call_count = [0]
        
        def loader():
            call_count[0] += 1
            time.sleep(0.1)  # 模拟耗时操作
            return "result"
        
        results = []
        actual_calls = []
        
        def task():
            result, is_actual = sf.do("key", loader)
            results.append(result)
            actual_calls.append(is_actual)
        
        # 创建5个线程同时调用
        threads = [threading.Thread(target=task) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # 验证结果
        self.assertEqual(call_count[0], 1, "回源函数应该只被调用1次")
        self.assertEqual(len(results), 5, "所有线程都应该获取到结果")
        self.assertEqual(results, ["result"] * 5, "所有线程都应该获取到相同的结果")
        self.assertEqual(sum(actual_calls), 1, "只有一个线程实际执行了回源函数")
    
    def test_singleflight_different_keys(self):
        """测试不同key的Singleflight应该独立执行"""
        sf = Singleflight()
        call_count = {"key1": 0, "key2": 0}
        
        def make_loader(key):
            def loader():
                call_count[key] += 1
                time.sleep(0.1)
                return f"result_{key}"
            return loader
        
        results = {"key1": [], "key2": []}
        
        def task(key):
            result, _ = sf.do(key, make_loader(key))
            results[key].append(result)
        
        # 为每个key创建3个线程
        threads = []
        for key in ["key1", "key2"]:
            for _ in range(3):
                t = threading.Thread(target=task, args=(key,))
                threads.append(t)
                t.start()
        
        for t in threads:
            t.join()
        
        # 验证结果
        self.assertEqual(call_count["key1"], 1, "key1的回源函数应该只被调用1次")
        self.assertEqual(call_count["key2"], 1, "key2的回源函数应该只被调用1次")
        self.assertEqual(results["key1"], ["result_key1"] * 3)
        self.assertEqual(results["key2"], ["result_key2"] * 3)


class TestTTLCache(unittest.TestCase):
    """测试TTLCache缓存系统"""
    
    def setUp(self):
        """每个测试前创建新的缓存实例"""
        self.cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
    
    def tearDown(self):
        """每个测试后停止缓存"""
        self.cache.stop()
    
    def test_basic_set_get(self):
        """测试基本的设置和获取"""
        self.cache.set("key1", "value1")
        self.cache.set("key2", "value2", ttl=5.0)
        
        self.assertEqual(self.cache.get("key1"), "value1")
        self.assertEqual(self.cache.get("key2"), "value2")
        self.assertEqual(self.cache.get("nonexistent"), None)
        self.assertEqual(self.cache.get("nonexistent", "default"), "default")
    
    def test_ttl_expiration(self):
        """测试TTL过期功能"""
        self.cache.set("key1", "value1", ttl=0.1)
        self.cache.set("key2", "value2", ttl=10.0)
        
        # 立即获取应该都存在
        self.assertEqual(self.cache.get("key1"), "value1")
        self.assertEqual(self.cache.get("key2"), "value2")
        
        # 等待key1过期
        time.sleep(0.2)
        
        # key1应该已过期
        self.assertIsNone(self.cache.get("key1"))
        # key2仍然存在
        self.assertEqual(self.cache.get("key2"), "value2")
    
    def test_contains_operator(self):
        """测试in运算符"""
        self.cache.set("key1", "value1", ttl=0.1)
        self.cache.set("key2", "value2", ttl=10.0)
        
        self.assertIn("key1", self.cache)
        self.assertIn("key2", self.cache)
        self.assertNotIn("nonexistent", self.cache)
        
        # 等待key1过期
        time.sleep(0.2)
        
        self.assertNotIn("key1", self.cache)
        self.assertIn("key2", self.cache)
    
    def test_delete(self):
        """测试删除功能"""
        self.cache.set("key1", "value1")
        self.cache.set("key2", "value2")
        
        self.assertTrue(self.cache.delete("key1"))
        self.assertIsNone(self.cache.get("key1"))
        self.assertEqual(self.cache.get("key2"), "value2")
        
        # 删除不存在的键
        self.assertFalse(self.cache.delete("nonexistent"))
    
    def test_clear(self):
        """测试清空缓存"""
        self.cache.set("key1", "value1")
        self.cache.set("key2", "value2")
        
        self.cache.clear()
        
        self.assertIsNone(self.cache.get("key1"))
        self.assertIsNone(self.cache.get("key2"))
        self.assertEqual(len(self.cache), 0)
    
    def test_len(self):
        """测试长度计算"""
        self.assertEqual(len(self.cache), 0)
        
        self.cache.set("key1", "value1", ttl=0.1)
        self.cache.set("key2", "value2", ttl=10.0)
        self.cache.set("key3", "value3", ttl=10.0)
        
        self.assertEqual(len(self.cache), 3)
        
        # 等待key1过期
        time.sleep(0.2)
        
        # len()会自动清理过期项
        self.assertEqual(len(self.cache), 2)
    
    def test_get_or_set_cache_hit(self):
        """测试get_or_set缓存命中"""
        self.cache.set("key", "cached_value", ttl=10.0)
        call_count = [0]
        
        def loader():
            call_count[0] += 1
            return "loaded_value"
        
        result = self.cache.get_or_set("key", loader)
        
        self.assertEqual(result, "cached_value")
        self.assertEqual(call_count[0], 0, "缓存命中时不应该调用loader")


class TestCacheBreakdownProtection(unittest.TestCase):
    """测试缓存击穿保护 - 核心测试"""
    
    def test_50_concurrent_requests_expired_key(self):
        """
        测试50个并发请求访问同一个已过期的Key
        验证回源函数只被调用1次
        """
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        # 1. 首先设置一个缓存项
        cache.set("hot_key", "initial_value", ttl=0.1)
        
        # 2. 等待缓存过期
        time.sleep(0.2)
        
        # 3. 准备统计变量
        loader_call_count = [0]
        results = []
        results_lock = threading.Lock()
        
        def loader():
            """回源函数 - 模拟耗时操作"""
            loader_call_count[0] += 1
            time.sleep(0.3)  # 模拟耗时，确保并发请求都能到达
            return f"loaded_value_{loader_call_count[0]}"
        
        def worker():
            """工作线程函数"""
            try:
                result = cache.get_or_set("hot_key", loader, ttl=10.0)
                with results_lock:
                    results.append(result)
            except Exception as e:
                with results_lock:
                    results.append(f"ERROR: {e}")
        
        # 4. 创建并启动50个线程
        threads = [threading.Thread(target=worker) for _ in range(50)]
        
        # 尽可能同时启动所有线程
        for t in threads:
            t.start()
        
        # 等待所有线程完成
        for t in threads:
            t.join()
        
        # 5. 验证结果
        print(f"\n=== 缓存击穿保护测试结果 ===")
        print(f"回源函数实际调用次数: {loader_call_count[0]}")
        print(f"成功获取结果的线程数: {len(results)}")
        print(f"所有线程获取的结果: {set(results)}")
        
        # 核心断言：回源函数必须只被调用1次
        self.assertEqual(
            loader_call_count[0], 
            1, 
            f"回源函数应该只被调用1次，但实际被调用了{loader_call_count[0]}次"
        )
        
        # 验证所有线程都获取到了相同的结果
        self.assertEqual(
            len(set(results)), 
            1, 
            f"所有线程应该获取到相同的结果，但实际有{len(set(results))}种不同结果"
        )
        
        # 验证结果是正确的
        expected_result = "loaded_value_1"
        self.assertEqual(
            results[0], 
            expected_result, 
            f"结果应该是'{expected_result}'，但实际是'{results[0]}'"
        )
        
        # 验证所有50个线程都成功获取到了结果
        self.assertEqual(
            len(results), 
            50, 
            f"应该有50个线程获取到结果，但实际只有{len(results)}个"
        )
        
        print(f"\n✅ 测试通过！")
        print(f"   - 50个并发请求同时访问已过期的Key")
        print(f"   - 回源函数实际只被调用了1次")
        print(f"   - 所有50个线程都成功获取到了相同的结果")
        
        cache.stop()
    
    def test_100_concurrent_requests_miss(self):
        """
        测试100个并发请求访问不存在的Key（缓存未命中）
        验证回源函数只被调用1次
        """
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        loader_call_count = [0]
        results = []
        results_lock = threading.Lock()
        
        def loader():
            loader_call_count[0] += 1
            time.sleep(0.3)  # 模拟耗时操作
            return f"loaded_data"
        
        def worker():
            try:
                result = cache.get_or_set("new_key", loader, ttl=10.0)
                with results_lock:
                    results.append(result)
            except Exception as e:
                with results_lock:
                    results.append(f"ERROR: {e}")
        
        # 创建100个线程
        threads = [threading.Thread(target=worker) for _ in range(100)]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        print(f"\n=== 缓存未命中测试结果 ===")
        print(f"回源函数实际调用次数: {loader_call_count[0]}")
        print(f"成功获取结果的线程数: {len(results)}")
        
        self.assertEqual(
            loader_call_count[0], 
            1, 
            f"回源函数应该只被调用1次，但实际被调用了{loader_call_count[0]}次"
        )
        
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(len(results), 100)
        
        print(f"\n✅ 测试通过！100个并发请求，回源函数只被调用1次")
        
        cache.stop()


class TestBackgroundCleanup(unittest.TestCase):
    """测试后台过期清理线程"""
    
    def test_background_cleanup_removes_expired_items(self):
        """测试后台线程自动清理过期项"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        # 设置多个不同过期时间的项
        cache.set("key1", "value1", ttl=0.1)
        cache.set("key2", "value2", ttl=0.1)
        cache.set("key3", "value3", ttl=10.0)
        
        # 初始状态
        self.assertEqual(len(cache), 3)
        
        # 等待过期和清理
        time.sleep(0.5)
        
        # 验证过期项已被清理
        self.assertIsNone(cache.get("key1"))
        self.assertIsNone(cache.get("key2"))
        self.assertEqual(cache.get("key3"), "value3")
        self.assertEqual(len(cache), 1)
        
        cache.stop()
    
    def test_heap_efficient_cleanup(self):
        """测试基于堆的高效清理"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        # 按不同过期顺序添加项
        cache.set("key_latest", "value", ttl=10.0)  # 最晚过期
        cache.set("key_earliest", "value", ttl=0.1)  # 最早过期
        cache.set("key_middle", "value", ttl=5.0)    # 中间过期
        
        # 堆应该按过期时间排序
        self.assertEqual(len(cache), 3)
        
        # 等待最早的过期
        time.sleep(0.3)
        
        # 应该只剩2个有效项
        self.assertEqual(len(cache), 2)
        
        cache.stop()


if __name__ == "__main__":
    # 运行测试
    unittest.main(verbosity=2)
