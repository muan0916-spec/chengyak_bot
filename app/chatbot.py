from __future__ import annotations

import json
from typing import List, Dict, Any, Tuple, Set
import re
from app.common import client, get_collection, embed_texts, CHAT_MODEL, ask_llm
from app.prompt_template import (
    build_qna_system_prompt,
    build_summary_system_prompt,
    build_eligibility_system_prompt,
    build_checklist_system_prompt,
    build_suggest_questions_system_prompt,
    build_profile_fields_planner_system_prompt,
)
# QnA에서 사용할 function tool 스펙
TOOLS_FOR_QNA = [
    {
        "type": "function",
        "name": "convert_deposit_and_rent",
        "description": "보증금 증감과 전환율 또는 월세 증감을 받아 서로를 계산해 준다.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["deposit_to_rent", "rent_to_deposit"],
                },
                "amount": {
                    "type": "integer",
                    "description": "보증금 또는 월세 변화량(원)",
                },
                "annual_rate_percent": {
                    "type": "number",
                    "description": "연 전환율(%) 예: 4.0 → 연 4%",
                },
            },
            "required": ["mode", "amount", "annual_rate_percent"],
        },
    },
]

# 기본 공고 ID (앱 최초 실행 시 선택되는 공고)
MAIN_ANNOUNCEMENT_ID = "2024년 1차 청년안심주택 공고문"

class CheongyakChatbot:
    def __init__(
        self,
        announcement_id: str = MAIN_ANNOUNCEMENT_ID,
        collection_name: str = "cheongyak_docs",
        top_k: int = 5,
    ):
        self.announcement_id = announcement_id
        self.collection = get_collection(collection_name)
        self.top_k = top_k

        self.available_functions = {
            "convert_deposit_and_rent": self.tool_convert_deposit_and_rent,
        }
    # ===== 내부 유틸 메서드 =====
    def _search_docs(self,query: str,top_k: int | None = None,source_filter: List[str] | None = None,) -> Dict[str, List[Any]]:

        if top_k is None:
            top_k = self.top_k

        query_vec = embed_texts([query])[0]

        conditions: List[Dict[str, Any]] = [{"announcement_id": self.announcement_id}]

        if source_filter:
            if len(source_filter) == 1:
                conditions.append({"source": source_filter[0]})
            else:
                conditions.append({"source": {"$in": source_filter}})

        if len(conditions) == 1:
            where: Dict[str, Any] = conditions[0]
        else:
            where = {"$and": conditions}

        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return results

    def _get_guide_context(self) -> str:
        """현재 선택된 공고의 'summary' 가이드 문서는 항상 답변 context에 포함한다."""
        if not self.announcement_id:
            return ""

        texts = []
        res = self.collection.get(
            where={
                "$and": [
                    {"announcement_id": self.announcement_id},
                    {"source": "guide"},
                ]
            },
            include=["documents", "metadatas"],
            limit=1000,
        )

        for doc, meta in zip(res["documents"], res["metadatas"]):
            filename = meta.get("filename", "").lower()
            # 파일명에 summary가 들어간 것만 항상 포함
            if "summary" in filename:
                texts.append(doc)

        return "\n\n".join(texts)

    @staticmethod
    def _merge_results(result_list: List[Dict[str, List[Any]]]) -> Dict[str, List[Any]]:
        """여러 번 검색한 결과를 하나로 합친다."""
        all_docs: List[str] = []
        all_metas: List[Dict[str, Any]] = []
        all_dists: List[float] = []

        for res in result_list:
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            dists = res.get("distances") or []

            if docs and isinstance(docs[0], list):
                docs = docs[0]
                metas = metas[0] if metas else [{}] * len(docs)
                dists = dists[0] if dists else [0.0] * len(docs)

            all_docs.extend(docs)
            all_metas.extend(metas)
            all_dists.extend(dists)

        return {
            "documents": [all_docs],
            "metadatas": [all_metas],
            "distances": [all_dists],
        }

    def _plan_retrieval(self, question: str) -> Dict[str, Any]:
        """질문을 보고 어떤 source/검색 쿼리를 쓸지 간단한 계획을 만든다."""
        system_prompt = """
        너는 청약 QnA 챗봇의 '검색 플래너'이다.

        사용할 수 있는 source:
        - guide: 사람이 정리한 가이드. 공고 전체 요약, 소득확인방법, 주택소유여부확인방법, 대출방법, 보증금 월세 상화전환, 중복지원, 필요서류 등
        - pdf: 청약 공고 원문 텍스트
        - unit: 단지/타입/면적 등 단위 주택 정보
        - price: 임대조건(보증금, 월임대료 등) 정보

        반드시 아래 JSON 형식으로만 출력하라.

        {
          "sources": ["guide", "pdf"],
          "queries": ["청년안심주택 신청 자격 요약", "무주택 세대원 정의"]
        }
        """

        res = client.responses.create(
            model=CHAT_MODEL,
            instructions=system_prompt,
            input=f"사용자 질문: {question}",
            max_output_tokens=300,
        )

        try:
            plan = json.loads(res.output_text)
        except json.JSONDecodeError:
            return {
                "sources": ["guide", "pdf", "unit", "price"],
                "queries": [question],
            }

        allowed_sources = {"guide", "pdf", "unit", "price"}
        sources = plan.get("sources") or ["guide", "pdf", "unit", "price"]
        sources = [s for s in sources if s in allowed_sources] or ["guide", "pdf"]

        queries = plan.get("queries") or [question]
        queries = [q for q in queries if isinstance(q, str) and q.strip()] or [question]

        return {
            "sources": sources,
            "queries": queries,
        }

    def _retrieve_with_planning(self, question: str, top_k: int | None = None) -> Dict[str, List[Any]]:
        """플래너 결과에 따라 여러 번 검색한 뒤 하나로 합친다."""
        plan = self._plan_retrieval(question)
        sources = plan["sources"]
        queries = plan["queries"]

        result_list: List[Dict[str, List[Any]]] = []
        for q in queries:
            res = self._search_docs(
                query=q,
                top_k=top_k,
                source_filter=sources,
            )
            result_list.append(res)

        merged = self._merge_results(result_list)
        return merged

    @staticmethod
    def _build_context_from_results(results: Dict[str, List[Any]]) -> str:
        """검색 결과를 [source=..., page=...] 형태의 컨텍스트 문자열로 변환한다."""
        docs_list = results.get("documents") or []
        metas_list = results.get("metadatas") or []

        if not docs_list:
            return "※ 검색된 컨텍스트가 없다. 공고 원문이나 담당 기관 안내를 반드시 함께 참고하라."

        if isinstance(docs_list[0], list):
            docs = docs_list[0]
            metas = metas_list[0] if metas_list else [{}] * len(docs)
        else:
            docs = docs_list
            metas = metas_list or [{}] * len(docs)

        if not docs:
            return "※ 검색된 컨텍스트가 없다. 공고 원문이나 담당 기관 안내를 반드시 함께 참고하라."

        blocks = []
        for doc, meta in zip(docs, metas):
            source = meta.get("source", "unknown")
            page = meta.get("page", None)
            row_index = meta.get("row_index", None)

            header_parts = [f"source={source}"]
            if page is not None:
                header_parts.append(f"page={page}")
            if row_index is not None:
                header_parts.append(f"row_index={row_index}")

            header = ", ".join(header_parts)
            block = f"[{header}]\n{doc}"
            blocks.append(block)

        context = "\n\n---\n\n".join(blocks)
        return context

    @staticmethod
    def _profile_to_text(profile: Dict[str, Any]) -> str:
        """프로필 dict를 한글 리스트 텍스트로 바꾼다."""
        lines = []
        for key, value in profile.items():
            if value is None or value == "":
                continue
            lines.append(f"- {key}: {value}")
        return "\n".join(lines)

    # ===== 프로필 입력 필드 설계 플래너 =====

    def plan_profile_fields(self, top_k: int | None = None) -> Dict[str, Any]:
        """자격 판정에 필요한 사용자 입력 필드 목록을 LLM으로 설계한다."""
        query = (
            "이 공고의 신청 자격, 대상자 요건, 소득 기준, 청약통장 요건, 우선순위 및 제외 대상과 같이 '신청 가능 여부'를 판단하는 핵심 규정"
        )
        results = self._search_docs(
            query=query,
            top_k=10,
            source_filter=["guide", "pdf", "unit"],
        )
        context = self._build_context_from_results(results)

        system_prompt = build_profile_fields_planner_system_prompt()
        user_message = (
            "아래 컨텍스트는 현재 선택된 청약 공고의 자격/대상/소득 관련 내용이다.\n"
            "이 공고에 대해 신청 자격을 대략적으로 판단하기 위해 꼭 필요한 사용자 정보 필드들을 반드시 JSON 형식으로 설계하라.\n\n"
            "모든 필드에는 반드시 description_ko를 포함하고, 사용자가 실제로 어떤 기준으로 입력해야 하는지 명확히 안내하는 설명을 작성하라. 예시는 아래 기본 필드를 참고하여 유사한 방식으로 설명하라.\n"
            """예시:
                {
                  "id": "age",
                  "label_ko": "나이",
                  "description_ko": "만 나이 기준으로 입력한다.",
                  "type": "integer",
                  "required": true,
                  "group": "기본 정보",
                  "priority": 1
                },
                {
                    "id": "household_type",
                    "label_ko": "세대 유형",
                    "description_ko": "예: 청년 1인 가구, 신혼부부, 한부모가구, 다자녀가구 등",
                    "type": "text",
                    "required": True,
                    "group": "기본 정보",
                    "priority": 1,
                }"""
            "주민등록번호나 연락처 등 불필요한 개인정보는 물어보아선 안 된다."
            "==================== 컨텍스트 시작 ====================\n"
            f"{context}\n"
            "==================== 컨텍스트 끝 ====================\n"
        )

        raw = ask_llm(system_prompt=system_prompt, user_message=user_message)

        # 4) JSON 파싱 + 방어 처리 (plan_profile_fields와 동일한 방식)
        if isinstance(raw, str):
            raw_str = raw.strip()
        else:
            raw_str = str(raw).strip()

        # ```json ... ``` 같은 코드블럭 제거
        if raw_str.startswith("```"):
            raw_str = re.sub(r"^```[a-zA-Z0-9_]*", "", raw_str).strip()
            raw_str = re.sub(r"```$", "", raw_str).strip()

        # 1차: 전체 문자열 그대로 JSON 파싱
        try:
            plan = json.loads(raw_str)
        except Exception:
            # 2차: 문자열 안에서 가장 먼저 등장하는 { ... } 블럭만 떼어서 다시 시도
            m = re.search(r"\{[\s\S]*?\}", raw_str)
            if m:
                candidate = m.group(0)
                try:
                    plan = json.loads(candidate)
                except Exception:
                    plan = {}
            else:
                plan = {}

        if not isinstance(plan, dict):
            plan = {}

        fields = plan.get("fields")
        if not isinstance(fields, list):
            fields = []

        cleaned_fields = []
        for f in fields:
            if isinstance(f, dict) and "id" in f and "label_ko" in f:
                cleaned_fields.append(f)

        # 아무 필드도 없으면 기본 필드 세트 사용
        if not cleaned_fields:
            cleaned_fields = [
                {
                    "id": "age",
                    "label_ko": "나이",
                    "description_ko": "만 나이 기준으로 입력한다.",
                    "type": "integer",
                    "required": True,
                    "group": "기본 정보",
                    "priority": 1,
                },
                {
                    "id": "household_type",
                    "label_ko": "세대 유형",
                    "description_ko": "예: 청년 1인 가구, 신혼부부, 한부모가구, 다자녀가구 등",
                    "type": "text",
                    "required": True,
                    "group": "기본 정보",
                    "priority": 1,
                },
                {
                    "id": "is_householder",
                    "label_ko": "세대주 여부",
                    "description_ko": "본인이 주민등록상 세대주인지 예/아니오로 답한다.",
                    "type": "boolean",
                    "required": True,
                    "group": "주택/세대 상태",
                    "priority": 1,
                },
                {
                    "id": "is_homeless_household",
                    "label_ko": "무주택 세대 여부",
                    "description_ko": "세대원 전원이 무주택인지 예/아니오로 답한다.",
                    "type": "boolean",
                    "required": True,
                    "group": "주택/세대 상태",
                    "priority": 1,
                },
                {
                    "id": "monthly_household_income",
                    "label_ko": "세대 월소득(추정)",
                    "description_ko": "세대 전체의 월 소득 합계를 대략적인 금액으로 적는다. (예: 250만 원)",
                    "type": "text",
                    "required": True,
                    "group": "소득",
                    "priority": 2,
                },
            ]

        return {"fields": cleaned_fields}


    # ===== function tool 구현부 =====
    def _run_function_calls(self, response, context):
        while True:
            # 이번 응답에서 function_call만 추출
            f_calls = [o for o in response.output if o.type == "function_call"]

            if not f_calls:
                # 더 이상 function_call이 없으면 최종 응답
                return response

            for fc in f_calls:
                func_name = fc.name
                func_args = json.loads(fc.arguments or "{}")
                print("> func:", func_name, func_args)

                func_obj = self.available_functions.get(func_name)
                if func_obj is None:
                    result = f"알 수 없는 함수입니다: {func_name}"
                else:
                    # kwargs로 함수 실행
                    result = func_obj(**func_args)

                # 모델에게 함수 실행 결과를 알려주는 special input
                context.append({
                    "type": "function_call_output",
                    "call_id": fc.call_id,
                    "output": json.dumps(result, ensure_ascii=False),
                })

            # 이전 응답 ID를 넘기면서 다음 단계 요청
            response = client.responses.create(
                model=CHAT_MODEL,
                instructions=self._last_system_prompt,  # 아래에서 세팅함
                input=context,
                tools=TOOLS_FOR_QNA,
                previous_response_id=response.id,
            )

    def tool_convert_deposit_and_rent(
            self,
            mode: str,
            amount: float,
            annual_rate_percent: float,
    ) -> dict:
        r = annual_rate_percent / 100.0

        if mode == "deposit_to_rent":
            monthly_change = int(round(amount * r / 12))
            return {
                "mode": mode,
                "deposit_change": int(amount),
                "monthly_rent_change": monthly_change,
                "annual_rate_percent": annual_rate_percent,
            }

        if mode == "rent_to_deposit":
            if r == 0:
                return {"error": "전환율이 0%이면 계산할 수 없습니다."}
            deposit_change = int(round(amount * 12 / r))
            return {
                "mode": mode,
                "deposit_change": deposit_change,
                "monthly_rent_change": int(amount),
                "annual_rate_percent": annual_rate_percent,
            }

        return {"error": f"지원하지 않는 mode입니다: {mode}"}

    # ===== 공개 메서드들 =====

    def answer_question(self, question: str, top_k: int | None = None) -> Dict[str, Any]:
        """일반 QnA: RAG + LLM + function calling"""

        guide_context = self._get_guide_context()
        results = self._retrieve_with_planning(question, top_k=top_k)
        search_context = self._build_context_from_results(results)

        context_text = ""
        if guide_context:
            context_text += "[GUIDE]\n" + guide_context + "\n\n"
        if search_context:
            context_text += "[SEARCH]\n" + search_context + "\n\n"

        system_prompt = build_qna_system_prompt()
        self._last_system_prompt = system_prompt  # _run_function_calls에서 다시 사용

        # 유저에게 실제로 보낼 입력(텍스트)
        user_input_text = (
            "다음은 현재 선택된 청약 공고에 대한 컨텍스트이다.\n"
            "==================== 컨텍스트 시작 ====================\n"
            f"{context_text}\n"
            "==================== 컨텍스트 끝 ====================\n\n"
            f"사용자 질문: {question}"
        )

        # Responses API는 input을 리스트로 줘도 된다 (데모와 동일한 구조)
        conversation = [
            {"role": "user", "content": user_input_text}
        ]

        # 1차 응답
        first_response = client.responses.create(
            model=CHAT_MODEL,
            instructions=system_prompt,
            input=conversation,
            tools=TOOLS_FOR_QNA,
        )

        # 필요 시 함수 호출 처리
        final_response = self._run_function_calls(first_response, conversation[:])

        answer_text = final_response.output_text

        return {
            "answer": answer_text,
            "context": context_text,
            "sources": results.get("metadatas", [[]])[0],
        }

    def summarize_announcement(self, top_k: int | None = None) -> str:
        """현재 공고를 한눈에 볼 수 있는 요약 카드 형태로 정리한다."""
        guide_context = self._get_guide_context()
        results = self._search_docs(
            "공고 전체 개요와 주요 내용", top_k=top_k, source_filter=["pdf"]
        )
        search_context = self._build_context_from_results(results)

        if guide_context:
            context = (
                "아래 [GUIDE:summary...] 블록은 사람이 직접 정리한 공고 요약이다. "
                "이를 기본 뼈대로 삼고, pdf 컨텍스트는 세부 보완용으로만 사용하라.\n\n"
                "==================== [GUIDE 컨텍스트] ====================\n"
                f"{guide_context}\n\n"
                "==================== [PDF 컨텍스트] ====================\n"
                f"{search_context}"
            )
        else:
            context = search_context

        system_prompt = build_summary_system_prompt()

        input_text = (
            "다음 컨텍스트는 특정 청약 공고의 일부 내용이다.\n"
            "- [GUIDE:summary...] 블록은 사람이 직접 정리한 핵심 요약이다.\n"
            "- 이를 기본 구조로 사용하고, 부족한 세부사항만 pdf 컨텍스트로 보완하라.\n\n"
            "==================== 컨텍스트 시작 ====================\n"
            f"{context}\n"
            "==================== 컨텍스트 끝 ====================\n"
        )

        res = client.responses.create(
            model=CHAT_MODEL,
            instructions=system_prompt,
            input=input_text,
            max_output_tokens=800,
        )

        return res.output_text

    def assess_eligibility(self, profile: Dict[str, Any], top_k: int | None = None) -> str:
        """사용자 프로필 기준으로 신청 가능성을 대략적으로 판정한다."""
        profile_text = self._profile_to_text(profile)
        results = self._search_docs(
            "신청 자격, 소득 기준, 대상 요건", top_k=top_k
        )
        context = self._build_context_from_results(results)

        system_prompt = build_eligibility_system_prompt()

        input_text = (
            "다음은 사용자의 기본 프로필 정보이다.\n"
            "이 정보를 바탕으로, 아래 컨텍스트에 포함된 청약 자격/소득/요건을 참고하여\n"
            "신청 가능성을 대략적으로 판단하라.\n\n"
            "=== 사용자 프로필 ===\n"
            f"{profile_text}\n\n"
            "=== 컨텍스트 ===\n"
            f"{context}\n"
        )

        res = client.responses.create(
            model=CHAT_MODEL,
            instructions=system_prompt,
            input=input_text,
            max_output_tokens=800,
        )

        return res.output_text

    def create_checklist(
        self, profile: Dict[str, Any] | None = None, top_k: int | None = None
    ) -> str:
        """신청 일정/서류/준비 사항을 미션/체크리스트 형태로 정리한다."""
        profile_text = self._profile_to_text(profile) if profile else "프로필 정보 없음"
        results = self._search_docs(
            "신청 일정, 서류 제출, 준비 사항", top_k=10
        )
        context = self._build_context_from_results(results)

        system_prompt = build_checklist_system_prompt()

        input_text = (
            "다음은 특정 청약 공고에 대한 컨텍스트와 사용자의 프로필이다.\n"
            "이를 바탕으로 사용자가 따라가기 쉬운 '미션/체크리스트'를 만들어라.\n\n"
            "=== 사용자 프로필 ===\n"
            f"{profile_text}\n\n"
            "=== 컨텍스트 ===\n"
            f"{context}\n"
        )

        res = client.responses.create(
            model=CHAT_MODEL,
            instructions=system_prompt,
            input=input_text,
            max_output_tokens=800,
        )

        return res.output_text

    def suggest_questions(self, top_k: int | None = None) -> List[str]:
        """이 공고를 처음 보는 사용자가 물을 법한 질문 리스트를 생성한다."""
        results = self._search_docs(
            "공고 전체 내용, 자격, 임대조건, 일정", top_k=top_k
        )
        context = self._build_context_from_results(results)

        system_prompt = build_suggest_questions_system_prompt()

        input_text = (
            "다음 컨텍스트는 특정 청약 공고의 일부이다.\n"
            "이 내용을 참고하여, 이 공고를 처음 보는 사용자가 많이 물어볼 법한 질문을 5~10개 만들어라.\n"
            "질문만 한 줄씩 출력하라.\n\n"
            "=== 컨텍스트 ===\n"
            f"{context}\n"
        )

        res = client.responses.create(
            model=CHAT_MODEL,
            instructions=system_prompt,
            input=input_text,
            max_output_tokens=600,
        )

        raw_text = res.output_text

        lines = [line.strip("-• ").strip() for line in raw_text.splitlines()]
        questions = [line for line in lines if line]

        return questions


def list_announcements(collection_name: str = "cheongyak_docs") -> List[str]:
    """Chroma 컬렉션에서 announcement_id 목록을 정리해 반환한다."""
    collection = get_collection(collection_name)
    res = collection.get(include=["metadatas"], limit=1000)

    ann_ids: Set[str] = set()
    metadatas = res.get("metadatas", [])

    if metadatas and isinstance(metadatas[0], list):
        for inner in metadatas:
            for meta in inner:
                ann = meta.get("announcement_id")
                if ann:
                    ann_ids.add(ann)
    else:
        for meta in metadatas:
            ann = meta.get("announcement_id")
            if ann:
                ann_ids.add(ann)

    return sorted(ann_ids)

