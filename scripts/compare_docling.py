"""Optional local PDF spot check with pre-downloaded Docling models, isolated from loading."""

import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cache = root / ".tmp"
cache.mkdir(exist_ok=True)
os.environ.setdefault("HF_HOME", str(cache / "hf"))
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = str(cache / "torch")


def compare():
    import pymupdf as pm
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from langchain_docling.loader import DoclingLoader, ExportType

    opts = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(num_threads=4, device=AcceleratorDevice.CPU),
    )
    cv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    for stem, page in [("qd8", 47), ("sysu7", 1), ("bd-endo", 23)]:
        out = cache / f"{stem}-{page}.pdf"
        with pm.open(root / "data/knowledge/china_pdf/raw" / (stem + ".pdf")) as src, pm.open() as tmp:
            tmp.insert_pdf(src, from_page=page - 1, to_page=page - 1)
            tmp.save(out)
        parts = DoclingLoader(file_path=str(out), converter=cv, export_type=ExportType.MARKDOWN).load()
        text = "\n".join(d.page_content for d in parts)
        out.with_suffix(".md").write_text(text, encoding="utf8")
        print(out.name, len(text), flush=True)


if __name__ == "__main__":
    compare()
