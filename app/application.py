import os
import sys

# 프로젝트 루트 / assets 경로 설정
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
BANNER_PATH = os.path.join(ASSETS_DIR, "banner_main.png")
AVATAR_PATH = os.path.join(ASSETS_DIR, "bot_avatar.png")

import streamlit as st

from app.chatbot import CheongyakChatbot, list_announcements  # 챗봇 로직 / 공고 리스트 가져오기

# 페이지 기본 설정
st.set_page_config(
    page_title="청약 공고 QnA 챗봇",
    layout="wide",
)

# 상단 배너 이미지
if os.path.exists(BANNER_PATH):
    st.image(BANNER_PATH, width="stretch")

# 타이틀 + 설명
st.title("청약 공고 QnA 챗봇")
st.write("청약 공고에 대해 무엇이든 물어보라.")

# ===== 세션 상태 초기화 =====

# 1) 사용 가능한 공고 목록 (Chroma에서 가져옴)
available_announcements = list_announcements()  # app.chatbot.list_announcements
if not available_announcements:
    st.error("ChromaDB에 인덱싱된 공고가 없습니다. 먼저 indexing.py를 실행하라.")
    st.stop()

# 2) 선택된 공고 id
if "selected_announcement" not in st.session_state:
    st.session_state.selected_announcement = available_announcements[0]

# 3) 챗봇 인스턴스
if "bot" not in st.session_state:
    st.session_state.bot = CheongyakChatbot(
        announcement_id=st.session_state.selected_announcement
    )

# QnA 메시지 히스토리
if "messages" not in st.session_state:
    st.session_state.messages = []

# 자격확인 모드 상태
if "eligibility" not in st.session_state:
    st.session_state.eligibility = {
        "active": False,
        "fields": [],
        "current_index": 0,
        "profile": {},
        "announcement_id": None,
        "finished": False,
        "history": [],
    }

# ===== 사이드바: 공고 선택 / 모드 선택 =====

with st.sidebar:
    if os.path.exists(AVATAR_PATH):
        st.image(AVATAR_PATH, width=80)
    st.markdown("청약 도우미")
    st.caption("청약 공고 요약, QnA, 자격 확인을 도와준다.")

    st.markdown("---")
    st.header("설정")

    # 공고 선택
    selected = st.selectbox(
        "공고 선택",
        options=available_announcements,
        index=available_announcements.index(st.session_state.selected_announcement)
        if st.session_state.selected_announcement in available_announcements
        else 0,
    )

    # 공고가 바뀌면 챗봇 / QnA 히스토리 리셋
    if selected != st.session_state.selected_announcement:
        st.session_state.selected_announcement = selected
        st.session_state.bot = CheongyakChatbot(announcement_id=selected)  # app.chatbot.CheongyakChatbot
        st.session_state.messages = []
        st.session_state.eligibility = {
            "active": False,
            "fields": [],
            "current_index": 0,
            "profile": {},
            "announcement_id": selected,
            "finished": False,
            "history": [],
        }

    st.markdown(f"**현재 공고:** {st.session_state.selected_announcement}")

    mode = st.radio(
        "모드 선택",
        options=[
            "QnA 대화",
            "공고 요약",
            "자격 판정 및 체크리스트 생성",
            "예상 질문 보기",
        ],
    )

bot: CheongyakChatbot = st.session_state.bot

# ===== 모드 1: QnA 대화 =====

if mode == "QnA 대화":
    st.subheader("QnA 대화")

    # 기존 대화 히스토리 출력
    for msg in st.session_state.messages:
        if msg["role"] == "assistant":
            with st.chat_message("assistant", avatar=AVATAR_PATH):
                st.markdown(msg["content"])
        else:
            with st.chat_message("user"):
                st.markdown(msg["content"])

    # 사용자 질문
    user_input = st.chat_input("청약 공고에 대해 궁금한 것을 물어보라.")
    if user_input:
        # 사용자 메시지 출력 및 히스토리 저장
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # 챗봇 답변 생성
        with st.chat_message("assistant", avatar=AVATAR_PATH):
            with st.spinner("답변 생성 중..."):
                result = bot.answer_question(user_input)  # CheongyakChatbot.answer_question
                answer = result["answer"]
                st.markdown(answer)

                # 히스토리에 챗봇 답변 저장
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

                # 참고 컨텍스트 / 출처
                with st.expander("근거 컨텍스트 / 출처 보기"):
                    st.markdown("**사용된 컨텍스트 일부:**")
                    st.text(result["context"][:3000])
                    st.markdown("**메타데이터 (source, page, row_index 등):**")
                    st.json(result["sources"])

# ===== 모드 2: 공고 요약 =====

elif mode == "공고 요약":
    st.subheader("공고 요약 카드")

    st.write(
        f"선택된 공고(**{st.session_state.selected_announcement}**)의 핵심 내용을 "
        "카드 형태로 정리한다."
    )

    if st.button("공고 요약 생성하기"):
        with st.spinner("공고 내용을 요약하는 중이다..."):
            summary = bot.summarize_announcement()  # CheongyakChatbot.summarize_announcement
        st.markdown("### 한눈에 보는 공고 요약")
        st.markdown(summary)

# ===== 모드 3: 자격 판정 + 체크리스트 =====

elif mode == "자격 판정 및 체크리스트 생성":
    st.subheader("자격 확인 + 체크리스트")

    elig = st.session_state.eligibility

    # 공고가 바뀌었으면 자격확인 상태 초기화
    if elig["announcement_id"] != st.session_state.selected_announcement:
        elig.update(
            active=False,
            fields=[],
            current_index=0,
            profile={},
            announcement_id=st.session_state.selected_announcement,
            finished=False,
            history=[],
        )

    # 1) 기존 자격확인 대화 출력
    for msg in elig["history"]:
        if msg["role"] == "assistant":
            with st.chat_message("assistant", avatar=AVATAR_PATH):
                st.markdown(msg["content"])
        else:
            with st.chat_message("user"):
                st.markdown(msg["content"])

    # 2) 아직 시작 안 했을 때
    if not elig["active"] and not elig["finished"]:
        st.info(
            "선택한 공고에 대해 대략적인 신청 자격을 확인하고, "
            "그 결과를 바탕으로 체크리스트를 만들어준다."
        )
        if st.button("자격 확인 시작하기"):
            with st.spinner("이 공고에 맞는 질문 항목을 설계하는 중이다..."):
                plan = bot.plan_profile_fields()  # CheongyakChatbot.plan_profile_fields
            fields = plan.get("fields", [])

            if not fields:
                st.warning(
                    "이 공고에 대해 자동으로 질문 목록을 설계하지 못했다. "
                    "나중에 다시 시도하거나, QnA 모드에서 직접 질문해 보라."
                )
            else:
                elig["active"] = True
                elig["fields"] = fields
                elig["current_index"] = 0
                elig["profile"] = {}
                elig["announcement_id"] = st.session_state.selected_announcement
                elig["history"].append(
                    {
                        "role": "assistant",
                        "content": (
                            "선택한 공고에 대해 자격을 대략적으로 확인해 보겠다.\n"
                            "몇 가지 질문을 할 테니 편하게 답하면 된다. "
                            "모든 결과는 참고용이며, 최종 자격 여부는 반드시 공고 원문과 "
                            "담당 기관에 확인해야 한다.\n"
                        ),
                    }
                )

                # 첫 질문
                first = fields[0]
                question = f"먼저, **{first.get('label_ko', first['id'])}** 을(를) 알려 달라."
                desc = first.get("description_ko")
                if desc:
                    question += f"\n\n{desc}"

                elig["history"].append({"role": "assistant", "content": question})

                st.rerun()

        st.stop()

    # 3) 질문 진행 중
    if elig["active"]:
        user_answer = st.chat_input("여기에 답을 입력하라.")
        if user_answer:
            idx = elig["current_index"]
            field = elig["fields"][idx]

            # 사용자 답변 저장
            elig["history"].append({"role": "user", "content": user_answer})
            elig["profile"][field["id"]] = user_answer

            # 다음 질문 또는 종료
            idx += 1
            if idx < len(elig["fields"]):
                elig["current_index"] = idx
                next_field = elig["fields"][idx]

                question = (
                    f"좋다. 다음으로 **{next_field.get('label_ko', next_field['id'])}** "
                    "에 대해 알려 달라."
                )
                desc = next_field.get("description_ko")
                if desc:
                    question += f"\n\n{desc}"

                elig["history"].append(
                    {"role": "assistant", "content": question}
                )

                st.rerun()
            else:
                # 마지막 질문까지 끝난 경우 → 자격/체크리스트 생성
                elig["active"] = False
                elig["finished"] = True

                with st.spinner("입력한 정보를 바탕으로 자격과 체크리스트를 정리하는 중이다..."):
                    eligibility_text = bot.assess_eligibility(elig["profile"])   # CheongyakChatbot.assess_eligibility
                    checklist_text = bot.create_checklist(elig["profile"])       # CheongyakChatbot.create_checklist

                result = (
                    "지금까지 입력한 정보를 정리하면 다음과 같다.\n\n"
                    f"{bot._profile_to_text(elig['profile'])}\n\n"
                    "이를 바탕으로 한 **자격 판정 요약**은 다음과 같다.\n\n"
                    f"{eligibility_text}\n\n"
                    "또한 신청을 준비하면서 참고할 수 있는 **체크리스트**는 다음과 같다.\n\n"
                    f"{checklist_text}\n\n"
                    "이 내용은 참고용 안내일 뿐이며, "
                    "최종 자격 여부와 절차는 반드시 공고 원문과 담당 기관 안내를 통해 확인해야 한다."
                )

                elig["history"].append(
                    {"role": "assistant", "content": result}
                )

                st.rerun()

        st.stop()

    # 4) 한 번 끝난 후 다시 시작할 때
    if elig["finished"] and not elig["active"]:
        st.success("자격 확인이 완료되었다. 다시 진행하고 싶으면 아래 버튼을 누르면 된다.")
        if st.button("다시 자격 확인하기"):
            elig.update(
                active=False,
                fields=[],
                current_index=0,
                profile={},
                finished=False,
                history=[],
            )
            st.rerun()

# ===== 모드 4: 예상 질문 보기 =====

elif mode == "예상 질문 보기":
    st.subheader("예상 질문 리스트")

    st.write(
        "이 공고를 처음 보는 사람이 많이 물어볼 법한 질문들을 봇이 자동으로 생성한다."
    )

    if st.button("예상 질문 생성하기"):
        with st.spinner("예상 질문을 생성하는 중이다..."):
            questions = bot.suggest_questions()  # CheongyakChatbot.suggest_questions

        st.markdown("### 이런 질문들을 해 볼 수 있다")
        for i, q in enumerate(questions, start=1):
            st.markdown(f"{i}. {q}")


