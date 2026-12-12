import json
import os

os.environ.setdefault("VLLM_USE_V1", "0")

try:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
except ImportError as e:
    # print("Cannot import vllm")
    pass

from lcb_runner.lm_styles import LMStyle
from lcb_runner.runner.base_runner import BaseRunner


class VLLMRunner(BaseRunner):
    def __init__(self, args, model):
        super().__init__(args, model)
        model_tokenizer_path = (
            model.model_name if args.local_model_path is None else args.local_model_path
        )
        llm_kwargs = {}
        max_model_len = int(getattr(args, "max_model_len", 0) or 0)
        if max_model_len > 0:
            llm_kwargs["max_model_len"] = max_model_len
        gpu_mem_util = float(getattr(args, "gpu_memory_utilization", 0.0) or 0.0)
        if gpu_mem_util > 0.0:
            llm_kwargs["gpu_memory_utilization"] = gpu_mem_util
        quantization = getattr(args, "quantization", None) or os.environ.get("VLLM_QUANTIZATION")
        if quantization and str(quantization).lower() not in {"none", "auto", ""}:
            llm_kwargs["quantization"] = str(quantization)
        elif str(quantization or "").lower() == "auto":
            lower_path = str(model_tokenizer_path).lower()
            if "awq" in lower_path:
                llm_kwargs["quantization"] = "awq_marlin"
            elif "gptq" in lower_path:
                llm_kwargs["quantization"] = "gptq_marlin"
        kv_cache_dtype = getattr(args, "kv_cache_dtype", None) or os.environ.get("VLLM_KV_CACHE_DTYPE")
        if kv_cache_dtype and str(kv_cache_dtype).lower() not in {"auto", "none", ""}:
            llm_kwargs["kv_cache_dtype"] = str(kv_cache_dtype)
        llm_kwargs["disable_async_output_proc"] = True
        vllm_device = getattr(args, "vllm_device", None) or os.environ.get("VLLM_DEVICE")
        if vllm_device and str(vllm_device).lower() not in {"auto", "none"}:
            llm_kwargs["device"] = vllm_device
        self.llm = LLM(
            model=model_tokenizer_path,
            tokenizer=model_tokenizer_path,
            tensor_parallel_size=args.tensor_parallel_size,
            dtype=args.dtype,
            enforce_eager=True,
            disable_custom_all_reduce=True,
            enable_prefix_caching=args.enable_prefix_caching,
            trust_remote_code=args.trust_remote_code,
            **llm_kwargs,
        )
        raw_stops = list(getattr(self.args, "stop", None) or [])
        if model.model_style in {
            LMStyle.CodeQwenInstruct,
            LMStyle.LLaMa3,
            LMStyle.DeepSeekR1,
            LMStyle.QwQ,
        }:
            effective_stops = [s for s in raw_stops if s and s != "###"]
        else:
            effective_stops = [s for s in raw_stops if s]

        self.sampling_params = SamplingParams(
            n=self.args.n,
            max_tokens=self.args.max_tokens,
            temperature=self.args.temperature,
            top_p=self.args.top_p,
            frequency_penalty=0,
            presence_penalty=0,
            stop=effective_stops,
        )
        self.last_batch_token_stats: list[dict[str, int | str]] = []
        self.token_cache: dict[str, dict[str, int | str]] = {}
        self._cache_dirty: bool = False
        if self.args.use_cache and self.cache_path:
            tok_cache_path = f"{self.cache_path}.tokens.json"
            if os.path.exists(tok_cache_path):
                try:
                    with open(tok_cache_path, "r", encoding="utf-8") as f:
                        self.token_cache = json.load(f)
                except Exception:
                    self.token_cache = {}

    def _run_single(self, prompt: str) -> list[str]:
        pass

    @staticmethod
    def _estimate_tokens_from_texts(prompt_text: str, completion_texts: list[str]) -> dict[str, int | str]:
        prompt_tokens = max(1, (len(str(prompt_text)) + 3) // 4) if prompt_text else 0
        completion_chars = sum(len(str(item or "")) for item in completion_texts)
        completion_tokens = max(1, (completion_chars + 3) // 4) if completion_chars else 0
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "token_source": "cache_char_approx",
        }

    @staticmethod
    def _extract_vllm_token_stats(vllm_output) -> dict[str, int | str]:
        prompt_token_ids = getattr(vllm_output, "prompt_token_ids", None) or []
        prompt_tokens = len(prompt_token_ids)
        completion_tokens = sum(
            len(getattr(item, "token_ids", None) or [])
            for item in (getattr(vllm_output, "outputs", None) or [])
        )
        return {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
            "token_source": "vllm_exact",
        }

    def save_cache(self):
        if (
            self.args.use_cache
            and self.cache_path
            and self.cache is not None
            and self._cache_dirty
        ):
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            tmp_path = f"{self.cache_path}.tmp.{os.getpid()}"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, indent=2)
            os.replace(tmp_path, self.cache_path)
            tok_path = f"{self.cache_path}.tokens.json"
            tok_tmp = f"{tok_path}.tmp.{os.getpid()}"
            with open(tok_tmp, "w", encoding="utf-8") as f:
                json.dump(self.token_cache, f, indent=2)
            os.replace(tok_tmp, tok_path)
            self._cache_dirty = False

    def run_batch(self, prompts: list[str]) -> list[list[str]]:
        outputs = [None for _ in prompts]
        batch_stats: list[dict[str, int | str] | None] = [None for _ in prompts]
        remaining_prompts = []
        remaining_indices = []
        # Only cache deterministic (temperature == 0.0) calls so multi-candidate
        # stochastic sampling (Best-of-N, N_0, N_r) never collapses to duplicate cached text.
        curr_temp = float(getattr(self.sampling_params, "temperature", 0.0) or 0.0)
        cache_eligible = bool(self.args.use_cache and self.cache is not None and curr_temp <= 1e-8)

        expected_n = int(getattr(self.sampling_params, "n", self.args.n))
        for prompt_index, prompt in enumerate(prompts):
            cache_key = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=True)
            if cache_eligible and cache_key in self.cache:
                if len(self.cache[cache_key]) == expected_n:
                    outputs[prompt_index] = self.cache[cache_key]
                    batch_stats[prompt_index] = self.token_cache.get(
                        cache_key,
                        self._estimate_tokens_from_texts(cache_key, self.cache[cache_key]),
                    )
                    continue
            remaining_prompts.append(prompt)
            remaining_indices.append(prompt_index)
        if remaining_prompts:
            vllm_outputs = self.llm.generate(remaining_prompts, self.sampling_params)
            if cache_eligible:
                assert len(remaining_prompts) == len(vllm_outputs)
                for index, remaining_prompt, vllm_output in zip(
                    remaining_indices, remaining_prompts, vllm_outputs
                ):
                    cache_key = (
                        remaining_prompt
                        if isinstance(remaining_prompt, str)
                        else json.dumps(remaining_prompt, ensure_ascii=True)
                    )
                    texts = [o.text for o in vllm_output.outputs]
                    stats = self._extract_vllm_token_stats(vllm_output)
                    self.cache[cache_key] = texts
                    self.token_cache[cache_key] = stats
                    self._cache_dirty = True
                    outputs[index] = texts
                    batch_stats[index] = stats
            else:
                for index, vllm_output in zip(remaining_indices, vllm_outputs):
                    outputs[index] = [o.text for o in vllm_output.outputs]
                    batch_stats[index] = self._extract_vllm_token_stats(vllm_output)
        self.last_batch_token_stats = [
            stats if stats is not None else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "token_source": "empty"}
            for stats in batch_stats
        ]
        return outputs
