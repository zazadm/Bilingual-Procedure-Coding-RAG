# ============================================================
# Standalone RAG Engine
# Medical Procedure Coding: ICHI + ICD-9-CM
# ============================================================

from pathlib import Path
import json
import os

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


# ------------------------------------------------------------
# Project configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

TOP_K = 5

EMBEDDING_MODEL = "gemini-embedding-2"
DIMENSIONS = 1536
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"

GENERATION_MODEL = "gemini-3.7-flash"

# ------------------------------------------------------------
# API configuration
# ------------------------------------------------------------

ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)


api_key = os.getenv("AVALAI_API_KEY")

if not api_key:
    raise ValueError(
        "AVALAI_API_KEY was not found in the .env file."
    )

client = OpenAI(
    api_key=api_key,
    base_url="https://api.avalai.ir/v1"
)


# ------------------------------------------------------------
# Knowledge-base paths
# ------------------------------------------------------------

ICHI_JSONL_PATH = (
    BASE_DIR / "data" / "documents" / "ichi_documents.jsonl"
)

ICD9CM_JSONL_PATH = (
    BASE_DIR / "data" / "documents" / "icd9cm_documents.jsonl"
)

# ------------------------------------------------------------
# FAISS / embedding paths
# ------------------------------------------------------------

EMBEDDING_DIR = BASE_DIR / "data" / "embeddings"
VECTOR_DB_DIR = BASE_DIR / "vector_db"

ICHI_FAISS_PATH = VECTOR_DB_DIR / "ichi_index.faiss"
ICD9CM_FAISS_PATH = VECTOR_DB_DIR / "icd9cm_index.faiss"

ICHI_METADATA_PATH = EMBEDDING_DIR / "ichi_embedding_metadata.json"
ICD9CM_METADATA_PATH = EMBEDDING_DIR / "icd9cm_embedding_metadata.json"

# ------------------------------------------------------------
# Resource loading utilities
# ------------------------------------------------------------

def load_document_lookup(jsonl_path):
    """
    Load JSONL documents and create a lookup dictionary
    keyed by record_id.
    """

    lookup = {}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:

            if not line.strip():
                continue

            doc = json.loads(line)
            record_id = str(doc["metadata"]["record_id"])

            if record_id in lookup:
                raise ValueError(
                    f"Duplicate record_id detected: {record_id}"
                )

            lookup[record_id] = doc

    return lookup


def load_rag_resources():
    """
    Load and validate all local resources required
    by the RAG engine.

    No API request is made by this function.
    """

    # Load FAISS indexes
    ichi_index = faiss.read_index(
        str(ICHI_FAISS_PATH)
    )

    icd9cm_index = faiss.read_index(
        str(ICD9CM_FAISS_PATH)
    )

    # Load embedding metadata
    with open(
        ICHI_METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        ichi_embedding_metadata = json.load(f)

    with open(
        ICD9CM_METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        icd9cm_embedding_metadata = json.load(f)

    # Vector index -> record_id mappings
    ichi_vector_to_record_id = [
        str(item["record_id"])
        for item in ichi_embedding_metadata["records"]
    ]

    icd9cm_vector_to_record_id = [
        str(item["record_id"])
        for item in icd9cm_embedding_metadata["records"]
    ]

    # Load document lookups
    ichi_doc_lookup = load_document_lookup(
        ICHI_JSONL_PATH
    )

    icd9cm_doc_lookup = load_document_lookup(
        ICD9CM_JSONL_PATH
    )

    # Validation
    ichi_ok = (
        ichi_index.ntotal == 791
        and len(ichi_vector_to_record_id) == 791
        and len(ichi_doc_lookup) == 791
    )

    icd9cm_ok = (
        icd9cm_index.ntotal == 795
        and len(icd9cm_vector_to_record_id) == 795
        and len(icd9cm_doc_lookup) == 795
    )

    if not ichi_ok:
        raise ValueError(
            "ICHI resource validation failed."
        )

    if not icd9cm_ok:
        raise ValueError(
            "ICD-9-CM resource validation failed."
        )

    return {
        "ichi_index": ichi_index,
        "icd9cm_index": icd9cm_index,
        "ichi_embedding_metadata": ichi_embedding_metadata,
        "icd9cm_embedding_metadata": icd9cm_embedding_metadata,
        "ichi_vector_to_record_id": ichi_vector_to_record_id,
        "icd9cm_vector_to_record_id": icd9cm_vector_to_record_id,
        "ichi_doc_lookup": ichi_doc_lookup,
        "icd9cm_doc_lookup": icd9cm_doc_lookup,
    }

print("Standalone RAG Engine configuration loaded.")


# ------------------------------------------------------------
# Query embedding
# ------------------------------------------------------------

def embed_query(query_text):
    """
    Generate a normalized embedding vector for a medical
    procedure query.

    This function makes one embedding API request.
    """

    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError(
            "query_text must be a non-empty string."
        )

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query_text.strip(),
        dimensions=DIMENSIONS,
        extra_body={
            "task_type": QUERY_TASK_TYPE
        }
    )

    query_vector = np.asarray(
        response.data[0].embedding,
        dtype=np.float32
    ).reshape(1, -1)

    if query_vector.shape != (1, DIMENSIONS):
        raise ValueError(
            f"Unexpected query embedding shape: "
            f"{query_vector.shape}"
        )

    faiss.normalize_L2(
        query_vector
    )

    return query_vector


# ------------------------------------------------------------
# Generic retrieval
# ------------------------------------------------------------

def retrieve_from_index(
    query_vector,
    index,
    vector_to_record_id,
    doc_lookup,
    top_k=TOP_K,
    code_field=None
):
    """
    Search a FAISS index and return ranked retrieval results.
    """

    scores, indices = index.search(
        query_vector,
        top_k
    )

    results = []

    for rank, (idx, score) in enumerate(
        zip(indices[0], scores[0]),
        start=1
    ):

        record_id = vector_to_record_id[
            int(idx)
        ]

        doc = doc_lookup[
            record_id
        ]

        metadata = doc["metadata"]

        result = {
            "rank": rank,
            "vector_index": int(idx),
            "record_id": record_id,
            "similarity_score": float(score),
            "english_phrase": metadata.get(
                "english_phrase"
            ),
            "persian_phrase": metadata.get(
                "persian_phrase"
            ),
            "speciality": metadata.get(
                "speciality"
            ),
            "content": doc.get(
                "content"
            )
        }

        if code_field is not None:
            result["code"] = metadata.get(
                code_field
            )

        results.append(result)

    return results


# ------------------------------------------------------------
# ICHI / ICD-9-CM retrieval wrappers
# ------------------------------------------------------------

def retrieve_ichi(
    query_vector,
    resources,
    top_k=TOP_K
):
    """
    Retrieve Top-K ICHI candidates.
    """

    return retrieve_from_index(
        query_vector=query_vector,
        index=resources["ichi_index"],
        vector_to_record_id=resources[
            "ichi_vector_to_record_id"
        ],
        doc_lookup=resources[
            "ichi_doc_lookup"
        ],
        top_k=top_k,
        code_field="ICHI_code"
    )


def retrieve_icd9cm(
    query_vector,
    resources,
    top_k=TOP_K
):
    """
    Retrieve Top-K ICD-9-CM candidates.
    """

    return retrieve_from_index(
        query_vector=query_vector,
        index=resources["icd9cm_index"],
        vector_to_record_id=resources[
            "icd9cm_vector_to_record_id"
        ],
        doc_lookup=resources[
            "icd9cm_doc_lookup"
        ],
        top_k=top_k,
        code_field="ICD-9cm_reference_code"
    )

# ------------------------------------------------------------
# Context builders
# ------------------------------------------------------------

def build_ichi_context(
    query_text,
    retrieval_results
):
    """
    Build generation context from retrieved ICHI candidates.
    """

    context_parts = [
        "ICHI RETRIEVAL CONTEXT",
        "",
        f"Medical procedure query: {query_text.strip()}",
        "",
        f"Retrieved candidates: {len(retrieval_results)}",
        ""
    ]

    for result in retrieval_results:

        context_parts.append(
            f"""
======================================================================
ICHI Candidate {result['rank']}
======================================================================

Rank: {result['rank']}
Similarity Score: {result['similarity_score']:.6f}

{result['content']}
""".strip()
        )

    return "\n\n".join(
        context_parts
    )


def build_icd9cm_context(
    query_text,
    retrieval_results
):
    """
    Build generation context from retrieved ICD-9-CM candidates.
    """

    context_parts = [
        "ICD-9-CM RETRIEVAL CONTEXT",
        "",
        f"Medical procedure query: {query_text.strip()}",
        "",
        f"Retrieved candidates: {len(retrieval_results)}",
        ""
    ]

    for result in retrieval_results:

        context_parts.append(
            f"""
======================================================================
ICD-9-CM Candidate {result['rank']}
======================================================================

Rank: {result['rank']}
Similarity Score: {result['similarity_score']:.6f}

{result['content']}
""".strip()
        )

    return "\n\n".join(
        context_parts
    )

# ------------------------------------------------------------
# End-to-end retrieval and context building
# ------------------------------------------------------------

def retrieve_and_build_context(
    query_text,
    resources,
    top_k=TOP_K
):
    """
    Embed one query, retrieve Top-K candidates from both
    knowledge bases, and build generation contexts.

    API usage:
        1 embedding request per query.
    """

    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError(
            "query_text must be a non-empty string."
        )

    query_text = query_text.strip()

    # One shared query embedding
    query_vector = embed_query(
        query_text
    )

    # Parallel knowledge-base retrieval
    ichi_results = retrieve_ichi(
        query_vector=query_vector,
        resources=resources,
        top_k=top_k
    )

    icd9cm_results = retrieve_icd9cm(
        query_vector=query_vector,
        resources=resources,
        top_k=top_k
    )

    # Build generation contexts
    ichi_context = build_ichi_context(
        query_text=query_text,
        retrieval_results=ichi_results
    )

    icd9cm_context = build_icd9cm_context(
        query_text=query_text,
        retrieval_results=icd9cm_results
    )

    return {
        "query": query_text,
        "top_k": top_k,
        "ichi_results": ichi_results,
        "icd9cm_results": icd9cm_results,
        "ichi_context": ichi_context,
        "icd9cm_context": icd9cm_context,
    }


# ------------------------------------------------------------
# Generation prompt builders
# ------------------------------------------------------------

def build_ichi_generation_prompt(
    query_text,
    ichi_context
):
    """
    Build the final grounded prompt for ICHI code selection.
    """

    prompt = f"""
You are a medical procedure coding assistant specializing in ICHI.

Your task is to assign the most appropriate ICHI code to the medical procedure.

Use ONLY the retrieved candidates provided in the ICHI context below.

Rules:
1. You MUST select a code that appears among the retrieved candidates.
2. Do NOT generate or select any code outside the retrieved candidates.
3. Compare the retrieved candidates based on the clinical meaning of the procedure and the ICHI Target, Action, and Means.
4. Consider retrieval rank and similarity score together with the semantic and classification evidence, and select the best-supported code.
5. Return ONLY valid JSON in exactly this format:
{{"code":"SELECTED_CODE"}}

MEDICAL PROCEDURE:
{query_text.strip()}

RETRIEVED ICHI CONTEXT:
{ichi_context}
""".strip()

    return prompt


def build_icd9cm_generation_prompt(
    query_text,
    icd9cm_context
):
    """
    Build the final grounded prompt for ICD-9-CM code selection.
    """

    prompt = f"""
You are a medical procedure coding assistant specializing in ICD-9-CM procedures.

Your task is to assign the most appropriate ICD-9-CM procedure code to the medical procedure.

Use ONLY the retrieved candidates provided in the ICD-9-CM context below.

Rules:
1. You MUST select a code that appears among the retrieved candidates.
2. Do NOT generate or select any code outside the retrieved candidates.
3. Compare the retrieved candidates based on the clinical meaning of the procedure and the classification evidence provided for each candidate.
4. Consider the code hierarchy, reference procedure description, included terms, synonyms, and excluded terms when relevant.
5. Consider retrieval rank and similarity score together with the semantic and classification evidence, and select the best-supported code.
6. Return ONLY valid JSON in exactly this format:
{{"code":"SELECTED_CODE"}}

MEDICAL PROCEDURE:
{query_text.strip()}

RETRIEVED ICD-9-CM CONTEXT:
{icd9cm_context}
""".strip()

    return prompt


# ------------------------------------------------------------
# Generation functions
# ------------------------------------------------------------

def generate_code(
    prompt,
    allowed_codes
):
    """
    Generate one code using the selected generation model.

    The returned code must belong to the retrieved Top-K
    candidate codes.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(
            "Prompt must be a non-empty string."
        )

    # Normalize allowed candidate codes
    allowed_codes = {
        str(code).strip()
        for code in allowed_codes
        if code is not None and str(code).strip()
    }

    if not allowed_codes:
        raise ValueError(
            "No valid candidate codes were provided."
        )

    # API request occurs ONLY when this function is called.
    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        response_format={
            "type": "json_object"
        }
    )

    raw_output = response.choices[0].message.content

    # Parse JSON
    try:
        parsed_output = json.loads(
            raw_output
        )
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Generation returned invalid JSON: {raw_output}"
        ) from e

    generated_code = str(
        parsed_output.get("code", "")
    ).strip()

    if not generated_code:
        raise ValueError(
            f"No 'code' found in generation output: {raw_output}"
        )

    # Enforce strict candidate selection programmatically
    if generated_code not in allowed_codes:
        raise ValueError(
            f"Generated code '{generated_code}' is outside "
            f"the retrieved candidate codes: "
            f"{sorted(allowed_codes)}"
        )

    return {
        "code": generated_code,
        "raw_output": raw_output
    }


def generate_ichi_code(
    query_text,
    ichi_context,
    ichi_results
):
    """
    Generate the final ICHI code from retrieved candidates.
    """

    prompt = build_ichi_generation_prompt(
        query_text=query_text,
        ichi_context=ichi_context
    )

    allowed_codes = [
        result["code"]
        for result in ichi_results
    ]

    return generate_code(
        prompt=prompt,
        allowed_codes=allowed_codes
    )


def generate_icd9cm_code(
    query_text,
    icd9cm_context,
    icd9cm_results
):
    """
    Generate the final ICD-9-CM code from retrieved candidates.
    """

    prompt = build_icd9cm_generation_prompt(
        query_text=query_text,
        icd9cm_context=icd9cm_context
    )

    allowed_codes = [
        result["code"]
        for result in icd9cm_results
    ]

    return generate_code(
        prompt=prompt,
        allowed_codes=allowed_codes
    )

# ------------------------------------------------------------
# End-to-end RAG coding
# ------------------------------------------------------------

def run_rag_coding(
    query_text,
    resources,
    top_k=TOP_K
):
    """
    End-to-end RAG coding for one medical procedure.

    Steps:
        1. Generate one shared query embedding
        2. Retrieve Top-K ICHI candidates
        3. Retrieve Top-K ICD-9-CM candidates
        4. Build separate contexts
        5. Generate ICHI code
        6. Generate ICD-9-CM code

    API usage per query:
        - 1 embedding request
        - 1 ICHI generation request
        - 1 ICD-9-CM generation request
    """

    # Validate query
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError(
            "query_text must be a non-empty string."
        )

    query_text = query_text.strip()

    # One shared query embedding
    query_vector = embed_query(
        query_text
    )

    # Retrieve candidates
    ichi_results = retrieve_ichi(
        query_vector=query_vector,
        resources=resources,
        top_k=top_k
    )

    icd9cm_results = retrieve_icd9cm(
        query_vector=query_vector,
        resources=resources,
        top_k=top_k
    )

    # Build separate contexts
    ichi_context = build_ichi_context(
        query_text=query_text,
        retrieval_results=ichi_results
    )

    icd9cm_context = build_icd9cm_context(
        query_text=query_text,
        retrieval_results=icd9cm_results
    )

    # Separate generation
    ichi_generation = generate_ichi_code(
        query_text=query_text,
        ichi_context=ichi_context,
        ichi_results=ichi_results
    )

    icd9cm_generation = generate_icd9cm_code(
        query_text=query_text,
        icd9cm_context=icd9cm_context,
        icd9cm_results=icd9cm_results
    )

    # Structured final output
    return {
        "query": query_text,
        "top_k": top_k,

        "ichi_code": ichi_generation["code"],
        "icd9cm_code": icd9cm_generation["code"],

        "ichi_results": ichi_results,
        "icd9cm_results": icd9cm_results,

        "ichi_context": ichi_context,
        "icd9cm_context": icd9cm_context,

        "ichi_raw_generation": ichi_generation["raw_output"],
        "icd9cm_raw_generation": icd9cm_generation["raw_output"]
    }



if __name__ == "__main__":

    print("Testing local RAG resource loading...")

    resources = load_rag_resources()

    print("=" * 60)
    print("STANDALONE RAG ENGINE — RESOURCE CHECK")
    print("=" * 60)

    print(
        "ICHI index vectors:",
        resources["ichi_index"].ntotal
    )
    print(
        "ICHI mappings:",
        len(resources["ichi_vector_to_record_id"])
    )
    print(
        "ICHI documents:",
        len(resources["ichi_doc_lookup"])
    )

    print()

    print(
        "ICD-9-CM index vectors:",
        resources["icd9cm_index"].ntotal
    )
    print(
        "ICD-9-CM mappings:",
        len(resources["icd9cm_vector_to_record_id"])
    )
    print(
        "ICD-9-CM documents:",
        len(resources["icd9cm_doc_lookup"])
    )



    print("=" * 60)
    print("STATUS: PASS")
    print("RESOURCE CHECK: PASS (NO API REQUEST IN RESOURCE LOADING)")
    print("=" * 60)