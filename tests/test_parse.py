import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from parse import Cpu, Disk, Gpu, Hw, Llm, Mem, Proc, Swap, parse_sample

FIXTURE = Path(__file__).parent / "fixtures" / "spark-idle.txt"
IDLE = [s for s in FIXTURE.read_text().split("__END__\n") if s.strip()]
HF_PATH = "/root/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B/snapshots/0f1e2d3c"


def with_time(sample: str, t: float) -> str:
    lines = sample.splitlines()
    return "\n".join([lines[0], str(t)] + lines[2:]) + "\n"


def vllm(t: float, metrics: str, port: int = 8000) -> str:
    models = json.dumps({"data": [{"id": HF_PATH, "max_model_len": 131072}]})
    return with_time(IDLE[0], t) + f"__LLM {port} /v1/models__\n{models}\n__LLM {port} /metrics__\n{metrics}\n"


def run(samples: list[str], interval: float = 2):
    memory, readings = None, []
    for s in samples:
        reading, memory = parse_sample(s, memory, interval)
        readings.append(reading)
    return readings


def vllm_metrics(gen, kv, secs, count, running=(1, 1), waiting=(1, 0)):
    return "\n".join([
        f'vllm:generation_tokens_total{{engine="0",model_name="q"}} {gen}',
        f'vllm:num_requests_running{{engine="0"}} {running[0]}',
        f'vllm:num_requests_running{{engine="1"}} {running[1]}',
        f'vllm:num_requests_waiting{{engine="0"}} {waiting[0]}',
        f'vllm:num_requests_waiting{{engine="1"}} {waiting[1]}',
        f'vllm:request_prefill_kv_computed_tokens_sum{{engine="0"}} {kv}',
        f'vllm:request_prefill_kv_computed_tokens_count{{engine="0"}} {count}',
        f'vllm:request_prefill_time_seconds_sum{{engine="0"}} {secs}',
        f'vllm:request_prefill_time_seconds_count{{engine="0"}} {count}',
    ])


class RealIdleSample(unittest.TestCase):
    def test_two_real_samples_from_spark_1(self):
        first, second = run(IDLE)
        self.assertIsNone(first.hw.cpu.util_pct, "first sample has no CPU delta")
        self.assertEqual(second.t, 1794584578.840930846)
        self.assertEqual(second.hw, Hw(
            uptime_s=242393.7,
            gpu=Gpu("NVIDIA GB10", 0.0, 38.0, 5.22, 405.0, []),
            mem=Mem(total_mb=124608, available_mb=112456, used_mb=12152, gpu_mb=0.0, system_mb=12152.0),
            swap=Swap(total_mb=16383, used_mb=2842),
            cpu=Cpu(util_pct=3.1, temp_c=40.8, cores=20, load1=0.84),
            disk=Disk(total_b=4031871553536, used_b=821652996096, avail_b=3005377822720),
        ))
        self.assertEqual(second.llms, ())

    def test_not_available_values_are_null(self):
        text = IDLE[0].replace("NVIDIA GB10, 0, 38, 5.16, 405", "NVIDIA GB10, [N/A], 39, [N/A], [N/A]").replace(
            "__APPS__\n", "__APPS__\n1234, /usr/bin/python3, [N/A]\n")
        (reading,) = run([text])
        self.assertEqual(reading.hw.gpu, Gpu("NVIDIA GB10", None, 39.0, None, None, [Proc(1234, "/usr/bin/python3", None)]))
        self.assertEqual((reading.hw.mem.gpu_mb, reading.hw.mem.system_mb), (None, None))

    def test_app_memory_splits_used_memory(self):
        text = IDLE[0].replace("__APPS__\n", "__APPS__\n4321, VLLM::EngineCore, 90000\n77, python3, 1000\n")
        (reading,) = run([text])
        self.assertEqual(reading.hw.mem, Mem(124608, 112504, 12104, 91000.0, 0.0))

    def test_sample_without_time_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no timestamp"):
            parse_sample(IDLE[0].replace("__TIME__\n", ""), None, 2)


class VllmRates(unittest.TestCase):
    def test_decode_prefill_and_queue_from_two_samples(self):
        first, second = run([
            vllm(100.0, vllm_metrics(gen=1000, kv=5000, secs=2.0, count=3)),
            vllm(102.0, vllm_metrics(gen=1100, kv=9000, secs=2.5, count=4)),
        ])
        self.assertEqual(first.llms, (Llm(8000, "vllm", "Qwen/Qwen3-30B-A3B", 131072, None, None, 2, 1, None),))
        self.assertEqual(second.llms, (Llm(8000, "vllm", "Qwen/Qwen3-30B-A3B", 131072, 50.0, 8000.0, 2, 1, None),))

    def test_prefill_is_held_for_twenty_seconds_then_null(self):
        readings = run([
            vllm(100.0, vllm_metrics(gen=0, kv=0, secs=0.0, count=0)),
            vllm(102.0, vllm_metrics(gen=0, kv=4000, secs=0.5, count=1)),
            vllm(112.0, vllm_metrics(gen=0, kv=4000, secs=0.5, count=1)),
            vllm(123.0, vllm_metrics(gen=0, kv=4000, secs=0.5, count=1)),
        ], interval=10)
        self.assertEqual([r.llms[0].prefill_tps for r in readings], [None, 8000.0, 8000.0, None])
        self.assertEqual([r.llms[0].decode_tps for r in readings], [None, 0.0, 0.0, 0.0])

    def test_counter_reset_gives_null_then_reseeds(self):
        readings = run([
            vllm(100.0, "vllm:generation_tokens_total 1000"),
            vllm(102.0, "vllm:generation_tokens_total 50"),
            vllm(104.0, "vllm:generation_tokens_total 150"),
        ])
        self.assertEqual([r.llms[0].decode_tps for r in readings], [None, None, 50.0])

    def test_gap_longer_than_ten_seconds_gives_null(self):
        readings = run([
            vllm(100.0, "vllm:generation_tokens_total 1000"),
            vllm(111.0, "vllm:generation_tokens_total 1100"),
        ])
        self.assertEqual(readings[1].llms[0].decode_tps, None)

    def test_prefill_from_local_compute_prompt_tokens(self):
        metrics = lambda local: "\n".join([
            "vllm:generation_tokens_total 0",
            f'vllm:prompt_tokens_by_source_total{{source="local_compute"}} {local}',
            'vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 999999',
        ])
        readings = run([vllm(100.0, metrics(100)), vllm(102.0, metrics(300))])
        self.assertEqual(readings[1].llms[0].prefill_tps, 100.0)

    def test_prefill_from_prompt_tokens_minus_cache_hits(self):
        metrics = lambda prompt, hits: f"vllm:generation_tokens_total 0\nvllm:prompt_tokens_total {prompt}\nvllm:prefix_cache_hits_total {hits}"
        readings = run([vllm(100.0, metrics(1000, 400)), vllm(102.0, metrics(3000, 1400))])
        self.assertEqual(readings[1].llms[0].prefill_tps, 500.0)

class LlamaCpp(unittest.TestCase):
    def sample(self, t, slot0, slot1):
        slots = json.dumps([
            {"id": 0, "is_processing": True, "n_decoded": slot0[0], "n_prompt_tokens_processed": slot0[1]},
            {"id": 1, "is_processing": False, "next_token": [{"n_decoded": slot1[0]}], "n_prompt_tokens_processed": slot1[1]},
        ])
        props = json.dumps({"model_path": "/models/gemma-3-27b-it-Q4_K_M.gguf", "default_generation_settings": {"n_ctx": 32768}})
        models = json.dumps({"data": [{"id": "ignored"}]})
        return with_time(IDLE[0], t) + f"__LLM 8080 /v1/models__\n{models}\n__LLM 8080 /slots__\n{slots}\n__LLM 8080 /props__\n{props}\n"

    def test_slot_rates(self):
        first, second = run([self.sample(100.0, (10, 100), (5, 50)), self.sample(102.0, (70, 300), (5, 50))])
        self.assertEqual(first.llms, (Llm(8080, "llama.cpp", "gemma-3-27b-it-Q4_K_M.gguf", 32768, None, None, 1, None, 2),))
        self.assertEqual(second.llms, (Llm(8080, "llama.cpp", "gemma-3-27b-it-Q4_K_M.gguf", 32768, 30.0, 100.0, 1, None, 2),))
        self.assertEqual(second.generation, {})

    def test_a_slot_that_starts_a_new_request_counts_zero_not_negative(self):
        _, second = run([self.sample(100.0, (500, 100), (5, 50)), self.sample(102.0, (20, 100), (25, 50))])
        self.assertEqual(second.llms[0].decode_tps, 10.0)


class OtherOpenAiServer(unittest.TestCase):
    def test_server_with_only_v1_models_gives_the_model_and_no_rates(self):
        models = json.dumps({"data": [{"id": "deepseek-v4"}]})
        (reading,) = run([with_time(IDLE[0], 100.0) + f"__LLM 8080 /v1/models__\n{models}\n"])
        self.assertEqual(reading.llms, (Llm(8080, "openai", "deepseek-v4", None, None, None, None, None, None),))


class TensorfoldRates(unittest.TestCase):
    def sample(self, t: float, gen: int, prompt: int, cached: int, running=0, waiting=0, secs=0.0, count=0, port: int = 8888) -> str:
        models = json.dumps({"data": [{"id": "DeepSeek-V4.1-Flash-1017", "max_model_len": 524288}]})
        metrics = "\n".join([
            f"tensorfold:generation_tokens_total {gen}",
            f"tensorfold:prompt_tokens_total {prompt}",
            f"tensorfold:prompt_tokens_cached_total {cached}",
            f"tensorfold:requests_running {running}",
            f"tensorfold:requests_waiting {waiting}",
            f"tensorfold:request_prefill_time_seconds_sum {secs}",
            f"tensorfold:request_prefill_time_seconds_count {count}",
        ])
        return with_time(IDLE[0], t) + f"__LLM {port} /v1/models__\n{models}\n__LLM {port} /metrics__\n{metrics}\n"

    def test_decode_prefill_and_queue_from_two_samples(self):
        first, second = run([
            self.sample(100.0, gen=3952, prompt=453504, cached=403456, running=1, waiting=0, secs=10.0, count=5),
            self.sample(102.0, gen=4152, prompt=460000, cached=403456, running=2, waiting=1, secs=12.0, count=6),
        ])
        self.assertEqual(first.llms, (Llm(8888, "tensorfold", "DeepSeek-V4.1-Flash-1017", 524288, None, None, 1, 0, None),))
        self.assertEqual(second.llms, (Llm(8888, "tensorfold", "DeepSeek-V4.1-Flash-1017", 524288, 100.0, 3248.0, 2, 1, None),))

    def test_cached_prompt_tokens_are_not_counted_as_prefill(self):
        _, second = run([
            self.sample(100.0, gen=0, prompt=1000, cached=0, secs=1.0, count=1),
            self.sample(102.0, gen=0, prompt=6000, cached=4000, secs=1.5, count=2),
        ])
        self.assertEqual(second.llms[0].prefill_tps, 2000.0)

    def test_prefill_uses_prefill_time_not_the_sample_interval_and_is_held(self):
        readings = run([
            self.sample(100.0, gen=0, prompt=0, cached=0, secs=0.0, count=0),
            self.sample(102.0, gen=0, prompt=700, cached=0, secs=0.5, count=1),
            self.sample(104.0, gen=0, prompt=700, cached=0, secs=0.5, count=1),
        ])
        self.assertEqual([r.llms[0].prefill_tps for r in readings], [None, 1400.0, 1400.0])

    def test_counter_reset_gives_null_then_reseeds(self):
        readings = run([
            self.sample(100.0, gen=1000, prompt=0, cached=0),
            self.sample(102.0, gen=50, prompt=0, cached=0),
            self.sample(104.0, gen=150, prompt=0, cached=0),
        ])
        self.assertEqual([r.llms[0].decode_tps for r in readings], [None, None, 50.0])

    def test_tensorfold_is_detected_before_the_openai_fallback(self):
        (reading,) = run([self.sample(100.0, gen=0, prompt=0, cached=0)])
        self.assertEqual(reading.llms[0].backend, "tensorfold")


class TensorfoldLiveDecode(unittest.TestCase):
    """`generation_tokens_total` only moves when a request finishes, so decode comes from the gauge."""

    def sample(self, t: float, total: int, running_tokens: int | None, running: int = 0) -> str:
        models = json.dumps({"data": [{"id": "GLM-5.3-Flash", "max_model_len": 1048576}]})
        lines = [
            f"tensorfold:generation_tokens_total {total}",
            f"tensorfold:requests_running {running}",
            "tensorfold:requests_waiting 0",
        ]
        if running_tokens is not None:
            lines.append(f"tensorfold:generation_tokens_running {running_tokens}")
        metrics = "\n".join(lines)
        return with_time(IDLE[0], t) + f"__LLM 8020 /v1/models__\n{models}\n__LLM 8020 /metrics__\n{metrics}\n"

    def test_decode_comes_from_the_live_gauge_not_the_total(self):
        readings = run([
            self.sample(100.0, total=1000, running_tokens=0, running=1),
            self.sample(102.0, total=1000, running_tokens=80, running=1),
            self.sample(104.0, total=1000, running_tokens=164, running=1),
        ])
        self.assertEqual([r.llms[0].decode_tps for r in readings], [None, 40.0, 42.0])

    def test_a_finished_request_reads_zero_not_a_spike(self):
        readings = run([
            self.sample(100.0, total=1000, running_tokens=0, running=1),
            self.sample(102.0, total=1000, running_tokens=84, running=1),
            self.sample(104.0, total=1084, running_tokens=0, running=0),
            self.sample(106.0, total=1084, running_tokens=0, running=0),
        ])
        self.assertEqual([r.llms[0].decode_tps for r in readings], [None, 42.0, 0.0, 0.0])
        self.assertEqual([list(r.generation.values()) for r in readings], [[1000], [1000], [1084], [1084]])

    def test_the_total_is_used_when_the_gauge_is_absent(self):
        readings = run([
            self.sample(100.0, total=1000, running_tokens=None),
            self.sample(102.0, total=1100, running_tokens=None),
        ])
        self.assertEqual(readings[1].llms[0].decode_tps, 50.0)


class BadInputFromASpark(unittest.TestCase):
    MODELS = json.dumps({"data": [{"id": "m"}]})

    def test_a_model_server_body_of_the_wrong_shape_gives_no_model_and_keeps_the_hardware(self):
        for body in ("__LLM 8080 /slots__\n[1]\n", "__LLM 8080 /slots__\n[]\n__LLM 8080 /props__\n[1]\n"):
            with self.subTest(body=body):
                (reading,) = run([with_time(IDLE[0], 100.0) + f"__LLM 8080 /v1/models__\n{self.MODELS}\n{body}"])
                self.assertEqual(reading.llms, ())
                self.assertEqual(reading.hw.cpu.cores, 20)

    def test_nan_and_infinite_metric_values_are_null(self):
        metrics = "vllm:generation_tokens_total NaN\nvllm:num_requests_running +Inf"
        first, second = run([vllm(100.0, "vllm:generation_tokens_total 5"), vllm(102.0, metrics)])
        self.assertEqual((second.llms[0].decode_tps, second.llms[0].running), (None, None))
        json.dumps(second.llms[0].__dict__, allow_nan=False)

    def test_an_nvidia_smi_error_line_gives_an_unavailable_gpu_not_a_rejected_sample(self):
        error = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."
        text = IDLE[0].replace("NVIDIA GB10, 0, 38, 5.16, 405", error).replace("__APPS__\n", f"__APPS__\n{error}\n")
        (reading,) = run([text])
        self.assertEqual(reading.hw.gpu, Gpu("unavailable", None, None, None, None, []))
        self.assertEqual(reading.hw.mem.used_mb, 12104)


class SeveralModels(unittest.TestCase):
    """One Spark can serve more than one engine; every configured port is reported."""

    @staticmethod
    def models(model_id: str) -> str:
        return json.dumps({"data": [{"id": model_id, "max_model_len": 4096}]})

    def two(self, t: float, gen_a: float, gen_b: float, prefill_a=(0.0, 0.0, 0.0), prefill_b=(0.0, 0.0, 0.0)) -> str:
        def metrics(gen, prefill):
            kv, secs, count = prefill
            return "\n".join([
                f"vllm:generation_tokens_total {gen}",
                f"vllm:request_prefill_kv_computed_tokens_sum {kv}",
                f"vllm:request_prefill_time_seconds_sum {secs}",
                f"vllm:request_prefill_time_seconds_count {count}",
            ])
        return (with_time(IDLE[0], t)
                + f"__LLM 8000 /v1/models__\n{self.models('/cache/models--acme--A/snapshots/1')}\n"
                + f"__LLM 8000 /metrics__\n{metrics(gen_a, prefill_a)}\n"
                + f"__LLM 8888 /v1/models__\n{self.models('/cache/models--acme--B/snapshots/2')}\n"
                + f"__LLM 8888 /metrics__\n{metrics(gen_b, prefill_b)}\n")

    def test_each_port_is_reported_with_its_own_rate(self):
        first, second = run([self.two(100.0, 1000, 2000), self.two(102.0, 1200, 2300)])
        self.assertEqual([(m.port, m.model) for m in first.llms], [(8000, "acme/A"), (8888, "acme/B")])
        self.assertEqual([m.decode_tps for m in second.llms], [100.0, 150.0])

    def test_prefill_is_held_per_port(self):
        readings = run([
            self.two(100.0, 0, 0, prefill_a=(0, 0.0, 0), prefill_b=(0, 0.0, 0)),
            self.two(102.0, 0, 0, prefill_a=(4000, 0.5, 1), prefill_b=(900, 0.3, 1)),
            self.two(104.0, 0, 0, prefill_a=(4000, 0.5, 1), prefill_b=(900, 0.3, 1)),
        ])
        self.assertEqual([m.prefill_tps for m in readings[2].llms], [8000.0, 3000.0])

    def test_a_broken_port_does_not_hide_the_other(self):
        text = with_time(IDLE[0], 100.0)
        text += f"__LLM 8000 /v1/models__\n{self.models('acme/A')}\n__LLM 8000 /metrics__\nvllm:generation_tokens_total 1\n"
        text += f"__LLM 8888 /v1/models__\n{self.models('acme/B')}\n__LLM 8888 /slots__\n[1]\n"
        (reading,) = run([text])
        self.assertEqual([(m.port, m.model) for m in reading.llms], [(8000, "acme/A")])


if __name__ == "__main__":
    unittest.main()
