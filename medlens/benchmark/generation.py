"""Synthesize questions. Context mode uses DeepEval, scenario mode never receives a chunk."""

import os
import re

from medlens.llm import MODEL
from medlens.loading.base import encode, require

from .files import OUT, corpus, rows, seeds
from .gateway import ask, parallel

INSTRUCTION = """你是中文检验知识检索题的出题人，只出一道可独立理解的单轮短问题。
严格遵守下列出题要求，问题用简体中文，主要面向正在看化验单的普通用户。只问一个知识点，保留需要的机构、检测指标或限定条件。
不要写答案、知识介绍、具体检测结果或患者身份信息。避免照抄原文、编造病史、暗示答案或出现‘上文/文中/这段资料’。
不要复述指令或自由补充额外问题。形式固定为问句，即使例子中有陈述句也只返回1条问句。仅返回JSON {"data":[{"input":"问题？"}]}。
出题要求如下
"""


def _adapter():
    os.environ.update(
        DEEPEVAL_TELEMETRY_OPT_OUT="1",
        DEEPEVAL_DISABLE_DOTENV="1",
        DEEPEVAL_UPDATE_WARNING_OPT_IN="0",
        DEEPEVAL_AUTO_TRACE="0",
        CONFIDENT_TRACE_SAMPLE_RATE="0",
        DEEPEVAL_DISABLE_LEGACY_KEYFILE="1",
    )
    from deepeval.models import DeepEvalBaseLLM

    class ChatModelAdapter(DeepEvalBaseLLM):
        def __init__(self, spec):
            self.spec = spec
            super().__init__(model=MODEL)

        def get_model_name(self):
            return MODEL

        def load_model(self):
            return MODEL

        def generate(self, prompt, schema=None):
            def check(raw):
                require(len(raw["data"]) == 1, "One question per task")
                text = raw["data"][0]["input"].strip()
                require(
                    6 <= len(text) <= 150 and re.search(r"[\u3400-\u9fff]", text), "Invalid question"
                )
                return schema.model_validate(raw)

            return ask(MODEL, INSTRUCTION + self.spec, prompt, check, stage="generation", tokens=1536)

        async def a_generate(self, prompt, schema=None):
            return self.generate(prompt, schema)

    return ChatModelAdapter


def specification(item):
    return encode({key: item[key] for key in ("intent", "style", "task")})


def generate():
    adapter = _adapter()
    from deepeval.synthesizer import Synthesizer
    from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig
    from deepeval.synthesizer.schema import SyntheticDataList
    from rich.progress import Progress

    docs = corpus()
    tasks = seeds()
    require(all(t["seed_chunk_id"] in docs for t in tasks), "Unmatched seed")

    def one(t):
        doc = docs[t["seed_chunk_id"]]
        model = adapter(specification(t))
        if t["mode"] == "context":
            # Our independent validation stage replaces the default model self-critique.
            synth = Synthesizer(
                model=model,
                async_mode=False,
                filtration_config=FiltrationConfig(critic_model=model, max_quality_retries=0),
                evolution_config=EvolutionConfig(num_evolutions=0),
            )
            progress = Progress(disable=True)
            result = synth.generate_goldens_from_contexts(
                [[doc.page_content]],
                max_goldens_per_context=1,
                include_expected_output=False,
                source_files=[doc.id],
                _progress=progress,
                _pbar_id=progress.add_task("pilot", total=1),
                _send_data=False,
            )
            require(len(result) == 1 and result[0].source_file == doc.id, "Invalid golden")
            question = result[0].input.strip()
        else:
            result = model.generate("请根据用户场景构造一道自然问题，不看资料原文。", SyntheticDataList)
            question = result.data[0].input.strip()
        return {
            **t,
            "question": question,
            "generator": MODEL,
            "seed_language": doc.metadata["language"],
            "collection": doc.metadata["collection"],
            "engine": "DeepEval" if t["mode"] == "context" else "scenario",
        }

    data = parallel(tasks, one, workers=3)
    rows(OUT / "candidates.jsonl", data)
    for d in data:
        print(d["id"], d["question"])
