"""Write precomputed embeddings into chunks.embedding."""
import argparse
import json

import numpy as np
import psycopg

from src.db.connection import get_conn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--model", required=True, help="model name, stored next to every vector")
    ap.add_argument("--dim", type=int, default=1024, help="must match vector(N) in schema.sql")
    args = ap.parse_args()

    rows = []
    with open(args.file, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            vec = np.asarray(r["embedding"], dtype=np.float32)
            if vec.shape != (args.dim,):
                raise SystemExit(f"{r['id']}: got {vec.shape[0]} dims, expected {args.dim}")
            rows.append((vec, args.model, r["id"]))

    with get_conn(register_vectors=True) as conn:
        known = {r[0] for r in conn.execute("SELECT id FROM chunks").fetchall()}
        unknown = [r[2] for r in rows if r[2] not in known]
        if unknown:
            print(f"warning: {len(unknown)} ids not in the database (re-run load_chunks?), e.g. {unknown[:3]}")
        with conn.cursor() as cur:
            cur.executemany("UPDATE chunks SET embedding = %s, embedding_model = %s WHERE id = %s",
                            [r for r in rows if r[2] in known])
        # cosine vector index (only the table owner can create it, other roles skip this)
        has_index = conn.execute("SELECT 1 FROM pg_indexes WHERE indexname = 'chunks_embedding_hnsw'").fetchone()
        if not has_index:
            try:
                with conn.transaction():          # savepoint: a refusal here keeps the UPDATEs above
                    conn.execute("CREATE INDEX chunks_embedding_hnsw "
                                 "ON chunks USING hnsw (embedding vector_cosine_ops)")
            except psycopg.errors.InsufficientPrivilege:
                print("note: no permission to create the vector index; ask the admin to create it")
        missing = conn.execute("SELECT count(*) FROM chunks WHERE embedding IS NULL").fetchone()[0]

    print(f"updated {len(rows) - len(unknown)} vectors; chunks still without embedding: {missing}")


if __name__ == "__main__":
    main()
