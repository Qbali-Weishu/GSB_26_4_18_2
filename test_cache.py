import threading
import time
import unittest
from typing import Any
from cache import (
    TTLCache, 
    Singleflight, 
    LoaderConfig, 
    RetryConfig, 
    FallbackStrategy,
    LoaderTimeoutError,
    LoaderFailedError,
    Metrics,
    HeapEntry,
    CacheEntry,
)


class TestSingleflight(unittest.TestCase):
    """测试Singleflight模式"""
    
    def test_singleflight_basic(self):
        """测试基本的Singleflight功能"""
        sf = Singleflight()
        call_count = [0]
        
        def loader():
            call_count[0] += 1
            time.sleep(0.1)
            return "result"
        
        results = []
        actual_calls = []
        
        def task():
            result, is_actual = sf.do("key", loader)
            results.append(result)
            actual_calls.append(is_actual)
        
        threads = [threading.Thread(target=task) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        self.assertEqual(call_count[0], 1)
        self.assertEqual(len(results), 5)
        self.assertEqual(results, ["result"] * 5)
        self.assertEqual(sum(actual_calls), 1)
    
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
        
        threads = []
        for key in ["key1", "key2"]:
            for _ in range(3):
                t = threading.Thread(target=task, args=(key,))
                threads.append(t)
                t.start()
        
        for t in threads:
            t.join()
        
        self.assertEqual(call_count["key1"], 1)
        self.assertEqual(call_count["key2"], 1)
        self.assertEqual(results["key1"], ["result_key1"] * 3)
        self.assertEqual(results["key2"], ["result_key2"] * 3)
    
    def test_singleflight_timeout(self):
        """测试Singleflight超时控制"""
        sf = Singleflight()
        
        def slow_loader():
            time.sleep(1.0)
            return "result"
        
        def wait_task():
            try:
                result, _ = sf.do("key", slow_loader, timeout=0.1)
                return ("success", result)
            except LoaderTimeoutError:
                return ("timeout", None)
        
        # 第一个线程执行慢任务
        exec_thread = threading.Thread(target=wait_task)
        exec_thread.start()
        
        # 等待一小段时间确保exec_thread已经开始执行
        time.sleep(0.05)
        
        # 第二个线程应该超时
        result = wait_task()
        self.assertEqual(result[0], "timeout")
        
        # 清理：等待执行线程完成
        exec_thread.join(timeout=2.0)
    
    def test_singleflight_exception(self):
        """测试Singleflight异常传播"""
        sf = Singleflight()
        
        def failing_loader():
            raise ValueError("测试异常")
        
        def task():
            try:
                result, _ = sf.do("key", failing_loader)
                return ("success", result)
            except ValueError as e:
                return ("error", str(e))
        
        results = []
        
        def run_task():
            results.append(task())
        
        threads = [threading.Thread(target=run_task) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # 所有线程都应该收到异常
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertEqual(r[0], "error")
            self.assertIn("测试异常", r[1])


class TestTTLCacheBasic(unittest.TestCase):
    """测试TTLCache基本功能"""
    
    def setUp(self):
        self.cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
    
    def tearDown(self):
        self.cache.stop()
    
    def test_basic_set_get(self):
        """测试基本的设置和获取"""
        self.cache.set("key1", "value1")
        self.cache.set("key2", "value2", ttl=5.0)
        
        self.assertEqual(self.cache.get("key1"), "value1")
        self.assertEqual(self.cache.get("key2"), "value2")
        self.assertIsNone(self.cache.get("nonexistent"))
        self.assertEqual(self.cache.get("nonexistent", "default"), "default")
    
    def test_ttl_expiration(self):
        """测试TTL过期功能"""
        self.cache.set("key1", "value1", ttl=0.1)
        self.cache.set("key2", "value2", ttl=10.0)
        
        self.assertEqual(self.cache.get("key1"), "value1")
        self.assertEqual(self.cache.get("key2"), "value2")
        
        time.sleep(0.2)
        
        # 已过期，但查询只返回None，不删除（解耦）
        self.assertIsNone(self.cache.get("key1"))
        self.assertEqual(self.cache.get("key2"), "value2")
    
    def test_contains_operator(self):
        """测试in运算符"""
        self.cache.set("key1", "value1", ttl=0.1)
        self.cache.set("key2", "value2", ttl=10.0)
        
        self.assertIn("key1", self.cache)
        self.assertIn("key2", self.cache)
        self.assertNotIn("nonexistent", self.cache)
        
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
        
        self.assertFalse(self.cache.delete("nonexistent"))
    
    def test_clear(self):
        """测试清空缓存"""
        self.cache.set("key1", "value1")
        self.cache.set("key2", "value2")
        
        self.cache.clear()
        
        self.assertIsNone(self.cache.get("key1"))
        self.assertIsNone(self.cache.get("key2"))
    
    def test_context_manager(self):
        """测试上下文管理器"""
        with TTLCache(default_ttl=1.0) as cache:
            cache.set("key", "value")
            self.assertEqual(cache.get("key"), "value")


class TestCacheBreakdownProtection(unittest.TestCase):
    """测试缓存击穿保护 - 核心测试"""
    
    def test_50_concurrent_requests_expired_key(self):
        """
        测试50个并发请求访问同一个已过期的Key
        验证回源函数只被调用1次
        """
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        cache.set("hot_key", "initial_value", ttl=0.1)
        
        time.sleep(0.2)
        
        loader_call_count = [0]
        results = []
        results_lock = threading.Lock()
        
        def loader():
            loader_call_count[0] += 1
            time.sleep(0.3)
            return f"loaded_value_{loader_call_count[0]}"
        
        def worker():
            try:
                result = cache.get_or_set("hot_key", loader, ttl=10.0)
                with results_lock:
                    results.append(result)
            except Exception as e:
                with results_lock:
                    results.append(f"ERROR: {e}")
        
        threads = [threading.Thread(target=worker) for _ in range(50)]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        print(f"\n=== 缓存击穿保护测试结果 ===")
        print(f"回源函数实际调用次数: {loader_call_count[0]}")
        print(f"成功获取结果的线程数: {len(results)}")
        print(f"所有线程获取的结果: {set(results)}")
        
        self.assertEqual(loader_call_count[0], 1)
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(results[0], "loaded_value_1")
        self.assertEqual(len(results), 50)
        
        print(f"\n✅ 测试通过！")
        cache.stop()
    
    def test_100_concurrent_requests_miss(self):
        """
        测试100个并发请求访问不存在的Key
        """
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        loader_call_count = [0]
        results = []
        results_lock = threading.Lock()
        
        def loader():
            loader_call_count[0] += 1
            time.sleep(0.3)
            return f"loaded_data"
        
        def worker():
            try:
                result = cache.get_or_set("new_key", loader, ttl=10.0)
                with results_lock:
                    results.append(result)
            except Exception as e:
                with results_lock:
                    results.append(f"ERROR: {e}")
        
        threads = [threading.Thread(target=worker) for _ in range(100)]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        print(f"\n=== 缓存未命中测试结果 ===")
        print(f"回源函数实际调用次数: {loader_call_count[0]}")
        
        self.assertEqual(loader_call_count[0], 1)
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(len(results), 100)
        
        print(f"\n✅ 测试通过！")
        cache.stop()


class TestHeapManagement(unittest.TestCase):
    """测试堆管理机制"""
    
    def test_version_invalidation(self):
        """测试版本号失效机制"""
        cache = TTLCache(default_ttl=10.0, cleanup_interval=0.1)
        
        cache.set("key", "value1", ttl=10.0)
        stats1 = cache.stats()
        heap_size1 = stats1["heap_size"]
        
        cache.set("key", "value2", ttl=10.0)
        stats2 = cache.stats()
        heap_size2 = stats2["heap_size"]
        
        # 堆大小应该增加（旧项保留，但会被标记为无效）
        self.assertGreater(heap_size2, heap_size1)
        
        # 但获取的应该是新值
        self.assertEqual(cache.get("key"), "value2")
        
        cache.stop()
    
    def test_heap_compaction(self):
        """测试堆压缩机制"""
        cache = TTLCache(
            default_ttl=10.0, 
            cleanup_interval=0.1,
            heap_compaction_threshold=1.5  # 降低阈值以便测试
        )
        
        for i in range(200):
            cache.set(f"key_{i}", f"value_{i}", ttl=0.01)
        
        time.sleep(0.1)
        
        for i in range(100):
            cache.set(f"new_key_{i}", f"new_value_{i}", ttl=100.0)
        
        stats = cache.stats()
        print(f"\n=== 堆压缩测试 ===")
        print(f"堆大小: {stats['heap_size']}")
        print(f"有效项数: {stats['size']}")
        
        # 验证数据正确性
        for i in range(100):
            self.assertEqual(cache.get(f"new_key_{i}"), f"new_value_{i}")
        
        cache.stop()


class TestCleanupDecoupling(unittest.TestCase):
    """测试清理与查询解耦"""
    
    def test_get_no_side_effects(self):
        """验证get操作没有副作用"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=10.0)
        
        cache.set("key", "value", ttl=0.1)
        
        time.sleep(0.2)
        
        stats_before = cache.stats()
        size_before = stats_before["size"]
        
        result = cache.get("key")
        
        stats_after = cache.stats()
        size_after = stats_after["size"]
        
        self.assertIsNone(result)
        self.assertEqual(size_before, size_after)
        
        cache.stop()
    
    def test_contains_no_side_effects(self):
        """验证in操作没有副作用"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=10.0)
        
        cache.set("key", "value", ttl=0.1)
        
        time.sleep(0.2)
        
        stats_before = cache.stats()
        size_before = stats_before["size"]
        
        key_exists = "key" in cache
        
        stats_after = cache.stats()
        size_after = stats_after["size"]
        
        self.assertFalse(key_exists)
        self.assertEqual(size_before, size_after)
        
        cache.stop()


class TestRetryMechanism(unittest.TestCase):
    """测试重试机制"""
    
    def test_retry_success(self):
        """测试重试成功"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        call_count = [0]
        
        def flaky_loader():
            call_count[0] += 1
            if call_count[0] < 3:
                raise ConnectionError("临时错误")
            return "success"
        
        config = LoaderConfig(
            retry_config=RetryConfig(
                max_attempts=3,
                retry_delay=0.01,
                exponential_backoff=False
            )
        )
        
        result = cache.get_or_set("key", flaky_loader, config=config)
        
        self.assertEqual(result, "success")
        self.assertEqual(call_count[0], 3)
        
        cache.stop()
    
    def test_retry_exhausted(self):
        """测试重试耗尽"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        call_count = [0]
        
        def always_fail():
            call_count[0] += 1
            raise ValueError("始终失败")
        
        config = LoaderConfig(
            retry_config=RetryConfig(
                max_attempts=2,
                retry_delay=0.01
            ),
            fallback_strategy=FallbackStrategy.RAISE_EXCEPTION
        )
        
        with self.assertRaises(LoaderFailedError):
            cache.get_or_set("key", always_fail, config=config)
        
        self.assertEqual(call_count[0], 2)
        
        cache.stop()


class TestFallbackStrategy(unittest.TestCase):
    """测试降级策略"""
    
    def test_fallback_return_none(self):
        """测试返回None降级"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        def failing_loader():
            raise ValueError("失败")
        
        config = LoaderConfig(
            fallback_strategy=FallbackStrategy.RETURN_NONE
        )
        
        result = cache.get_or_set("key", failing_loader, config=config)
        
        self.assertIsNone(result)
        
        cache.stop()
    
    def test_fallback_return_default(self):
        """测试返回默认值降级"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        def failing_loader():
            raise ValueError("失败")
        
        config = LoaderConfig(
            fallback_strategy=FallbackStrategy.RETURN_DEFAULT,
            fallback_value="default_value"
        )
        
        result = cache.get_or_set("key", failing_loader, config=config)
        
        self.assertEqual(result, "default_value")
        
        cache.stop()
    
    def test_fallback_return_stale(self):
        """测试返回过期值降级"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        cache.set("key", "old_value", ttl=0.1)
        
        time.sleep(0.2)
        
        stats = cache.stats()
        self.assertGreater(stats["stale_cache_size"], 0)
        
        def failing_loader():
            raise ValueError("失败")
        
        config = LoaderConfig(
            fallback_strategy=FallbackStrategy.RETURN_STALE,
            fallback_value="ultimate_fallback"
        )
        
        result = cache.get_or_set("key", failing_loader, config=config)
        
        self.assertEqual(result, "old_value")
        
        cache.stop()
    
    def test_fallback_stale_not_available(self):
        """测试没有过期值时返回默认值"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        def failing_loader():
            raise ValueError("失败")
        
        config = LoaderConfig(
            fallback_strategy=FallbackStrategy.RETURN_STALE,
            fallback_value="ultimate_fallback"
        )
        
        result = cache.get_or_set("nonexistent_key", failing_loader, config=config)
        
        self.assertEqual(result, "ultimate_fallback")
        
        cache.stop()


class TestTimeoutControl(unittest.TestCase):
    """测试超时控制"""
    
    def test_get_or_set_timeout(self):
        """测试get_or_set超时"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        def slow_loader():
            time.sleep(1.0)
            return "result"
        
        config = LoaderConfig(
            timeout=0.1,
            fallback_strategy=FallbackStrategy.RETURN_DEFAULT,
            fallback_value="timeout_fallback"
        )
        
        result = cache.get_or_set("key", slow_loader, config=config)
        
        self.assertEqual(result, "timeout_fallback")
        
        cache.stop()
    
    def test_timeout_raise_exception(self):
        """测试超时抛出异常"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        def slow_loader():
            time.sleep(1.0)
            return "result"
        
        config = LoaderConfig(
            timeout=0.1,
            fallback_strategy=FallbackStrategy.RAISE_EXCEPTION
        )
        
        with self.assertRaises(LoaderTimeoutError):
            cache.get_or_set("key", slow_loader, config=config)
        
        cache.stop()


class TestMetrics(unittest.TestCase):
    """测试监控指标"""
    
    def test_hit_miss_metrics(self):
        """测试命中/未命中指标"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        cache.set("key1", "value1")
        
        cache.get("key1")
        cache.get("key1")
        cache.get("nonexistent")
        
        metrics = cache.get_metrics()
        
        self.assertEqual(metrics.hit_count, 2)
        self.assertEqual(metrics.miss_count, 1)
        self.assertAlmostEqual(metrics.hit_rate, 2.0 / 3.0)
        
        cache.stop()
    
    def test_load_metrics(self):
        """测试回源指标"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        def success_loader():
            return "success"
        
        def fail_loader():
            raise ValueError("失败")
        
        cache.get_or_set("success_key", success_loader)
        
        config = LoaderConfig(fallback_strategy=FallbackStrategy.RETURN_NONE)
        cache.get_or_set("fail_key", fail_loader, config=config)
        
        metrics = cache.get_metrics()
        
        self.assertEqual(metrics.load_success_count, 1)
        self.assertEqual(metrics.load_failure_count, 1)
        self.assertEqual(metrics.load_success_rate, 0.5)
        
        cache.stop()
    
    def test_stats_method(self):
        """测试stats方法"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        cache.set("key", "value")
        
        stats = cache.stats()
        
        self.assertIn("size", stats)
        self.assertIn("heap_size", stats)
        self.assertIn("stale_cache_size", stats)
        self.assertIn("active_singleflight_calls", stats)
        self.assertIn("metrics", stats)
        
        cache.stop()
    
    def test_reset_metrics(self):
        """测试重置指标"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        cache.set("key", "value")
        cache.get("key")
        
        metrics_before = cache.get_metrics()
        self.assertGreater(metrics_before.hit_count, 0)
        
        cache.reset_metrics()
        
        metrics_after = cache.get_metrics()
        self.assertEqual(metrics_after.hit_count, 0)
        
        cache.stop()


class TestMaxSizeEviction(unittest.TestCase):
    """测试大小限制和淘汰策略"""
    
    def test_max_size_eviction(self):
        """测试超过大小时的淘汰"""
        cache = TTLCache(
            default_ttl=10.0, 
            cleanup_interval=0.1,
            max_size=3
        )
        
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")
        
        self.assertEqual(len(cache), 3)
        
        cache.set("key4", "value4")
        
        self.assertEqual(len(cache), 3)
        
        stats = cache.stats()
        self.assertEqual(stats["size"], 3)
        
        cache.stop()


class TestBoundaryScenarios(unittest.TestCase):
    """测试边界场景"""
    
    def test_empty_cache(self):
        """测试空缓存"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        self.assertEqual(len(cache), 0)
        self.assertIsNone(cache.get("key"))
        self.assertNotIn("key", cache)
        self.assertFalse(cache.delete("key"))
        
        cache.stop()
    
    def test_negative_ttl(self):
        """测试负的TTL"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        cache.set("key", "value", ttl=-1.0)
        
        self.assertIsNone(cache.get("key"))
        self.assertNotIn("key", cache)
        
        cache.stop()
    
    def test_zero_ttl(self):
        """测试零TTL"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        cache.set("key", "value", ttl=0.0)
        
        self.assertIsNone(cache.get("key"))
        
        cache.stop()
    
    def test_none_value(self):
        """测试None值"""
        cache = TTLCache(default_ttl=1.0, cleanup_interval=0.1)
        
        cache.set("key", None)
        
        self.assertIsNone(cache.get("key"))
        self.assertIn("key", cache)
        
        cache.stop()
    
    def test_same_key_multiple_updates(self):
        """测试同一个key多次更新"""
        cache = TTLCache(default_ttl=10.0, cleanup_interval=0.1)
        
        for i in range(100):
            cache.set("key", f"value_{i}")
        
        self.assertEqual(cache.get("key"), "value_99")
        self.assertIn("key", cache)
        
        cache.stop()
    
    def test_concurrent_read_write(self):
        """测试并发读写"""
        cache = TTLCache(default_ttl=10.0, cleanup_interval=0.1)
        
        stop_event = threading.Event()
        errors = []
        errors_lock = threading.Lock()
        
        def writer():
            try:
                for i in range(100):
                    cache.set(f"key_{i}", f"value_{i}")
                    time.sleep(0.001)
            except Exception as e:
                with errors_lock:
                    errors.append(e)
        
        def reader():
            try:
                while not stop_event.is_set():
                    for i in range(100):
                        cache.get(f"key_{i}")
                    time.sleep(0.001)
            except Exception as e:
                with errors_lock:
                    errors.append(e)
        
        writer_thread = threading.Thread(target=writer)
        reader_threads = [threading.Thread(target=reader) for _ in range(5)]
        
        writer_thread.start()
        for t in reader_threads:
            t.start()
        
        writer_thread.join()
        stop_event.set()
        for t in reader_threads:
            t.join(timeout=1.0)
        
        self.assertEqual(len(errors), 0, f"发生了错误: {errors}")
        
        cache.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
