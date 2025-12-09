"""
    python -m app.indexing
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd
from pypdf import PdfReader

from app.common import BASE_DIR, DATA_DIR, get_collection, embed_texts


RAW_PDF_DIR = DATA_DIR / "raw_pdf"
PROCESSED_DIR = DATA_DIR / "processed"
GUIDE_DIR = DATA_DIR / "guide"


# ===== 텍스트 쪼개기 =====

def chunk_text(text: str, max_chars: int = 1000) -> List[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end])
        start = end
    return chunks


# ===== PDF 로딩 =====
"""
raw_pdf 폴더에서 PDF 파일을 읽어와 페이지 단위로 텍스트를 추출하고,
chunk_text로 잘라서 문서 리스트를 만든다.
반환: docs, metadatas, ids, announcement_ids
"""
def load_pdf_docs() -> Tuple[List[str], List[Dict], List[str], List[str]]:
    docs: List[str] = []
    metadatas: List[Dict] = []
    ids: List[str] = []
    announcement_ids_set: set[str] = set()

    pdf_files = list(RAW_PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print("[PDF] raw_pdf 폴더에 pdf 파일이 없습니다.")
        return docs, metadatas, ids, []

    for pdf_path in pdf_files:
        # pdf 파일 이름(확장자 제외)을 announcement_id로 사용
        announcement_id = pdf_path.stem
        announcement_ids_set.add(announcement_id)

        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            chunks = chunk_text(text, max_chars=1000)
            for chunk_idx, chunk in enumerate(chunks):
                doc_id = f"{announcement_id}-pdf-{pdf_path.stem}-p{page_idx}-c{chunk_idx}" #pdf id정보
                docs.append(chunk) #pdf 실제 내용
                metadatas.append(
                    {
                        "source": "pdf",
                        "announcement_id": announcement_id,
                        "filename": pdf_path.name,
                        "page": page_idx,
                    }
                )
                ids.append(doc_id)

    print(f"[PDF] 문서 조각 {len(docs)}개 생성")
    return docs, metadatas, ids, sorted(announcement_ids_set)



# ===== guide txt 로딩 =====

def load_guide_docs_for(announcement_id: str) -> Tuple[List[str], List[Dict], List[str]]:
    docs: List[str] = []
    metadatas: List[Dict] = []
    ids: List[str] = []

    subdir = GUIDE_DIR / announcement_id #가이드 폴더에서 선택된 공고의 폴더 확인
    if not subdir.exists():
        print(f"[GUIDE] announcement_id={announcement_id} 에 대한 guide 폴더가 없습니다.")
        return docs, metadatas, ids

    guide_files = list(subdir.glob("*.txt")) #선택된 공고의 가이드 폴더에서 가이드 문서들 불러오기
    if not guide_files:
        print(f"[GUIDE] announcement_id={announcement_id} 폴더에 txt 파일이 없습니다.")
        return docs, metadatas, ids

    for file_path in guide_files:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_text(text, max_chars=1000)
        for idx, chunk in enumerate(chunks):
            doc_id = f"{announcement_id}-guide-{file_path.stem}-c{idx}"
            docs.append(chunk)
            metadatas.append(
                {
                    "source": "guide",
                    "announcement_id": announcement_id,
                    "filename": str(file_path.relative_to(GUIDE_DIR)),
                }
            )
            ids.append(doc_id)

    print(f"[GUIDE] announcement_id={announcement_id} 문서 조각 {len(docs)}개 생성")
    return docs, metadatas, ids


# ===== 엑셀(unit, price) 로딩 =====
def row_to_korean_text(row: pd.Series) -> str:
# 한 행(row)을 "컬럼명: 값, 컬럼명: 값, ..." 형태의 한국어 설명 문장으로 바꾸는 함수
    parts = []
    for col, val in row.items():
        if pd.isna(val) or val == "":
            continue
        parts.append(f"{col}: {val}")
    return ", ".join(parts)


def load_unit_price_docs_for(announcement_id: str) -> Tuple[List[str], List[Dict], List[str]]:
    docs: List[str] = []
    metadatas: List[Dict] = []
    ids: List[str] = []

    subdir = PROCESSED_DIR / announcement_id
    unit_path = subdir / "unit.xlsx"
    price_path = subdir / "price.xlsx"

    # ===== unit.xlsx =====
    if unit_path.exists():
        df_unit = pd.read_excel(unit_path)
        before = len(docs)
        for idx, row in df_unit.iterrows():
            text = row_to_korean_text(row)
            if not text:
                continue
            doc_id = f"{announcement_id}-unit-{idx}"
            docs.append(text)
            metadatas.append(
                {
                    "source": "unit",
                    "announcement_id": announcement_id,
                    "row_index": int(idx),
                    "filename": str(unit_path.relative_to(PROCESSED_DIR)),
                }
            )
            ids.append(doc_id)
        print(
            f"[UNIT] announcement_id={announcement_id} "
            f"행 {len(df_unit)}개 중 {len(docs) - before}개 문서 생성"
        )
    else:
        print(f"[UNIT] announcement_id={announcement_id} 에 대한 unit.xlsx 가 없습니다.")

    # ===== price.xlsx =====
    if price_path.exists():
        df_price = pd.read_excel(price_path)
        before = len(docs)
        for idx, row in df_price.iterrows():
            text = row_to_korean_text(row)
            if not text:
                continue
            doc_id = f"{announcement_id}-price-{idx}"
            docs.append(text)
            metadatas.append(
                {
                    "source": "price",
                    "announcement_id": announcement_id,
                    "row_index": int(idx),
                    "filename": str(price_path.relative_to(PROCESSED_DIR)),
                }
            )
            ids.append(doc_id)
        print(
            f"[PRICE] announcement_id={announcement_id} "
            f"행 {len(df_price)}개 중 {len(docs) - before}개 문서 생성"
        )
    else:
        print(f"[PRICE] announcement_id={announcement_id} 에 대한 price.xlsx 가 없습니다.")

    return docs, metadatas, ids



# ===== 메인 인덱싱 로직 =====

def build_index():
    collection = get_collection(name="cheongyak_docs")

    # 항상 전체 삭제 후 다시 인베딩
    try:
        collection.delete(where={})
        print("[CLEANUP] 기존 컬렉션 문서를 모두 삭제했다.")
    except Exception as e:
        print(f"[CLEANUP] 삭제 중 예외(무시 가능): {e}")

    all_docs: List[str] = []
    all_metadatas: List[Dict] = []
    all_ids: List[str] = []

    # 1) PDF (모든 공고 공통) + 공고 목록 확보
    pdf_docs, pdf_meta, pdf_ids, announcement_ids = load_pdf_docs()
    all_docs.extend(pdf_docs)
    all_metadatas.extend(pdf_meta)
    all_ids.extend(pdf_ids)

    # 2) 각 공고별 guide / unit / price
    for ann_id in announcement_ids:
        guide_docs, guide_meta, guide_ids = load_guide_docs_for(ann_id)
        all_docs.extend(guide_docs)
        all_metadatas.extend(guide_meta)
        all_ids.extend(guide_ids)

        up_docs, up_meta, up_ids = load_unit_price_docs_for(ann_id)
        all_docs.extend(up_docs)
        all_metadatas.extend(up_meta)
        all_ids.extend(up_ids)

    if not all_docs:
        print("[INDEX] 추가할 문서가 없습니다. 경로와 파일을 확인하세요.")
        return

    print(f"[INDEX] 총 문서 조각 수: {len(all_docs)}")

    embeddings = embed_texts(all_docs)

    collection.add(
        ids=all_ids,
        documents=all_docs,
        metadatas=all_metadatas,
        embeddings=embeddings,
    )

    print(f"[INDEX] Chroma 컬렉션에 {len(all_docs)}개 문서 인덱싱 완료")



if __name__ == "__main__":
    print(f"프로젝트 루트: {BASE_DIR}")
    print(f"RAW_PDF_DIR: {RAW_PDF_DIR}")
    print(f"PROCESSED_DIR: {PROCESSED_DIR}")
    print(f"GUIDE_DIR: {GUIDE_DIR}")
    build_index()


