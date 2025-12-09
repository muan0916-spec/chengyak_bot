from pathlib import Path

from openai import OpenAI
import chromadb

# ===== 기본 경로 설정 =====

# 프로젝트 루트 폴더 (cheongyak_bot/)
BASE_DIR = Path(__file__).resolve().parent.parent

# 데이터 / 크로마 폴더 경로
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chromadb"

# ===== 모델 =====

CHAT_MODEL = "gpt-4o"
EMBEDDING_MODEL = "text-embedding-3-small"

# ===== OpenAI, Chroma 클라이언트 =====
client = OpenAI()
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

# 문서 저장할 Chroma 컬렉션 가져오기
def get_collection(name: str = "cheongyak_docs"):
    return chroma_client.get_or_create_collection(name=name)

# ===== 임베딩 함수 =====

def embed_texts(texts: list[str]) -> list[list[float]]:

    # 빈 문자열 방지용
    cleaned = [t if t is not None else "" for t in texts]

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=cleaned,
    )
    return [item.embedding for item in response.data]


# ===== LLM 호출 함수 =====

def ask_llm(system_prompt: str, user_message: str) -> str:
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content or ""
