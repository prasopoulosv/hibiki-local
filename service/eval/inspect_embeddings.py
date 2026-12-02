"""Export the indexed document chunks and plot their embeddings by source."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import re
from textwrap import shorten

from core.page_retrieval import source_page
from db_schemas.index_parts import restore_collection_indexes

DATA = Path(__file__).resolve().parents[1] / "data"
EXPORTS = (
    ("chunks_embeddings", ("Embedding", "Chunk", "Source")),
    ("chunks_only", ("Chunk", "Source")),
    ("embeddings_only", ("Embedding",)),
)


def load_chunks(database):
    from qdrant_client import QdrantClient

    if not (database / "meta.json").is_file():
        raise FileNotFoundError(f"Build the document index first. No index found at {database}.")
    restore_collection_indexes(database)
    chunks = []
    with closing(QdrantClient(path=str(database))) as client:
        if not client.collection_exists("1"):
            raise ValueError(f"No document collection found in {database}.")
        offset = None
        while True:
            points, offset = client.scroll(
                "1", offset=offset, limit=512, with_payload=["text", "source"], with_vectors=True,
            )
            for point in points:
                chunks.append({"Embedding": point.vector, "Chunk": point.payload["text"],
                               "Source": point.payload["source"]})
            if offset is None:
                break
    if not chunks:
        raise ValueError(f"The document index at {database} contains no chunks.")
    return chunks


def write_exports(chunks, out_dir):
    for name, fields in EXPORTS:
        with (
            (out_dir / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as csv_file,
            (out_dir / f"{name}.json").open("w", encoding="utf-8") as json_file,
        ):
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            separator = "[\n"
            for chunk in chunks:
                row = {field: chunk[field] for field in fields}
                if "Embedding" in row:
                    # Preserve the inspection script's JSON field format in both exports.
                    row["Embedding"] = json.dumps(row["Embedding"], allow_nan=False)
                writer.writerow(row)
                json_file.write(separator + json.dumps(row, ensure_ascii=False))
                separator = ",\n"
            json_file.write("\n]\n")


def plot_projection(coordinates, sources, counts, title, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for source, count in sorted(counts.items()):
        subset = coordinates[sources == source]
        label = f"{shorten(source, width=55, placeholder='…')} ({count:,})"
        axes.scatter(subset[:, 0], subset[:, 1], label=label, alpha=0.6, s=12,
                     edgecolors="none")
    axes.set(title=title, xlabel="Dimension 1", ylabel="Dimension 2")
    axes.grid(alpha=0.25)
    axes.legend(bbox_to_anchor=(1.03, 1), loc="upper left", fontsize=8)
    figure.savefig(path, dpi=300)


def inspect(persona, out_dir):
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    chunks = load_chunks(DATA / persona / "docs_db")
    vectors = np.asarray([chunk["Embedding"] for chunk in chunks], dtype=np.float32)
    if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError("The document index must contain finite, equal-length vectors.")
    pages = [source_page(chunk["Source"]) for chunk in chunks]
    sources = np.array([page[0] if isinstance(page, tuple) else page for page in pages])
    counts = dict(Counter(sources.tolist()))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {len(chunks):,} indexed chunks with {vectors.shape[1]} dimensions.", flush=True)
    write_exports(chunks, out_dir)

    plots = {}
    if min(vectors.shape) >= 2:
        print("Generating PCA and t-SNE plots.", flush=True)
        pca = PCA(n_components=2, random_state=42)
        pca_points = pca.fit_transform(vectors)
        variance = pca.explained_variance_ratio_.tolist()
        plots["pca"] = {"file": "Figure_1_PCA.png",
                        "explained_variance_ratio": variance if np.isfinite(variance).all() else None}
        plot_projection(pca_points, sources, counts, "PCA of chunk embeddings by source",
                        out_dir / plots["pca"]["file"])

        perplexity = min(30, len(chunks) - 1)
        init = "pca" if pca.explained_variance_[0] > 0 else "random"
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, init=init)
        plots["tsne"] = {"file": "Figure_2_tSNE.png", "perplexity": perplexity}
        plot_projection(tsne.fit_transform(vectors), sources, counts,
                        "t-SNE of chunk embeddings by source", out_dir / plots["tsne"]["file"])
    else:
        print("The plots require at least two chunks and two embedding dimensions.", flush=True)

    report = out_dir / "chunk_embeddings_evaluation.json"
    summary = {"persona": persona, "chunk_count": len(chunks), "dimensions": vectors.shape[1],
               "source_counts": counts, "plots": plots,
               "exports": [f"{name}.{ext}" for name, _ in EXPORTS for ext in ("csv", "json")]}
    report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default=os.environ.get("HIBIKI_PERSONA", "fred_hirasuna"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", args.persona):
        parser.error("Use a valid Hibiki persona ID.")
    try:
        print(f"Report saved to {inspect(args.persona, args.out_dir)}")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Chunk embedding inspection failed. {exc}\n")


if __name__ == "__main__":
    main()
