"""Wide-question path: router, breadth retrieval, map (concurrency 3), reduce, coverage, SSE.
Fake LLM + fake retriever + fake refs index: no models, no network, no data files."""
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

import agent
import app as app_mod
import config
import fake_check
import llm
import refs
import wide

PLANNER_HEAD = "You plan retrieval for questions"
ROUTER_HEAD, MAP_HEAD, REDUCE_HEAD = "You route questions", "You read excerpts from ONE", "You answer a question that spans"


def _chunk(cid, doc, text, subject="Financial Reporting", level="CA Final", chapter="8", unit="1"):
    return {"chunk_id": cid, "doc_id": doc, "level": level, "subject": subject, "part": "",
            "doc_type": "study_material", "chapter": chapter, "unit": unit, "para_no": "1.1", "labels": [],
            "page_start": 1, "exam_session": "", "framework": None, "heading_path": [], "text": text}


# 25 documents: d00..d24, two chunks each; d00 = Ind AS 24, d01 = AS 18, d02 = s.188 Companies Act
CHUNKS = {}
for i in range(25):
    for j in (1, 2):
        cid = f"d{i:02d}#{j}"
        CHUNKS[cid] = _chunk(cid, f"d{i:02d}", f"doc {i} chunk {j} related party text", chapter=str(i))
CHUNKS["d00#1"]["text"] = "Ind AS 24 requires disclosure of related party relationships and transactions."
CHUNKS["d01#1"]["text"] = "AS 18 Related Party Disclosures applies to reporting enterprises."
CHUNKS["d02#1"]["text"] = "Section 188 of the Companies Act requires board approval for related party contracts."
INDEX = {"Ind AS 24": ["d00#1", "d00#2"], "AS 18": ["d01#1"], "Companies Act s.188": ["d02#1", "d02#2"],
         "IT-2025 s.188": ["d24#1"]}


class FakeRetriever:
    chunks = CHUNKS

    def retrieve(self, query, filters=None, k=8, trace=None):
        """Each concept finds its own standard's doc first, then 7 docs of its own:
        Ind AS 24 -> d00, d03-d09; AS 18 -> d01, d10-d16; s.188 -> d02, d17-d23 (24 docs; d24 never)."""
        if trace is not None:
            trace["query"] = query
        first, start = (("d00", 3) if "Ind AS 24" in query else ("d01", 10) if "AS 18" in query else ("d02", 17))
        order = [f"{first}#1"] + [f"d{i:02d}#1" for i in range(start, start + 7)]
        return [CHUNKS[c] for c in order][:k]

    def rerank(self, query, ids, pre_n=40):
        return [CHUNKS[i] for i in dict.fromkeys(ids)]


@pytest.fixture
def fake_refs(monkeypatch):
    monkeypatch.setattr(refs, "load_index", lambda: INDEX)
    monkeypatch.setattr(refs, "expand", lambda node, exclude=frozenset(): [c for c in INDEX.get(node, []) if c not in exclude])


CONCEPTS = [{"query": "related party disclosures Ind AS 24"}, {"query": "related party disclosures AS 18"},
            {"query": "related party transactions section 188 Companies Act"}]


def fake_chat_factory(route="wide", concepts=CONCEPTS, not_relevant=("d05",), fail=("d06",), cite=(1, 2, 3)):
    state = {"active": 0, "max_active": 0, "calls": {"router": 0, "planner": 0, "map": 0, "reduce": 0, "answer": 0}}
    lock = threading.Lock()

    def chat(messages, model=None, json_mode=False, max_tokens=None, **kw):
        system, user = messages[0]["content"], messages[-1]["content"]
        base = {"prompt_tokens": 10, "completion_tokens": 5, "seconds": 0.01, "finish_reason": "stop"}
        if kw.get("role") == "verify":
            return fake_check.reply(messages)
        if system.startswith(ROUTER_HEAD):
            state["calls"]["router"] += 1
            return {**base, "text": json.dumps({"route": route, "concepts": concepts})}
        if system.startswith(PLANNER_HEAD):
            state["calls"]["planner"] += 1
            return {**base, "text": json.dumps({"sub_questions": [
                {"query": "related parties", "level": None, "subjects": [], "framework": None}]})}
        if system.startswith(MAP_HEAD):
            with lock:
                state["calls"]["map"] += 1
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.02)
            with lock:
                state["active"] -= 1
            doc = next(c["doc_id"] for c in CHUNKS.values() if f"\n{c['text']}" in user)
            if doc in fail:
                raise RuntimeError("map timeout")
            text = "NOT RELEVANT" if doc in not_relevant else f"- {doc} rule [1]"
            return {**base, "text": text}
        if system.startswith(REDUCE_HEAD):
            state["calls"]["reduce"] += 1
            state["reduce_user"] = user
            return {**base, "text": " ".join(f"Point [{n}]." for n in cite) + " Also Section 999."}
        state["calls"]["answer"] += 1
        return {**base, "text": "Narrow answer [1]."}
    return chat, state


def test_nodes_for_names_standards_and_narrows_sections_to_the_named_act():
    assert wide.nodes_for("related party disclosures AS 18", INDEX) == ["AS 18"]
    assert wide.nodes_for("related party transactions section 188 Companies Act", INDEX) == ["Companies Act s.188"]
    assert set(wide.nodes_for("transactions under section 188", INDEX)) == {"Companies Act s.188", "IT-2025 s.188"}
    assert wide.nodes_for("CARO reporting on related parties", INDEX) == []


def test_breadth_groups_by_document_keeps_top_20_and_ranks_ref_docs_first(fake_refs):
    events = []
    docs, found, tr = wide.breadth_retrieve("Q", CONCEPTS, FakeRetriever(), max_docs=20, per_doc=3,
                                            progress=events.append)
    assert len(docs) == 20 and len(found) == 24 and tr["docs_found"] == 24
    assert {d["doc_id"] for d in docs[:3]} == {"d00", "d01", "d02"}    # named via refs and hybrid: ranked first
    assert "d24" not in found                                          # IT-2025 s.188 is not the Act named
    assert all(len(d["chunks"]) <= 3 and {c["doc_id"] for c in d["chunks"]} == {d["doc_id"]} for d in docs)
    assert [e["concept"] for e in events] == [1, 2, 3] and tr["concepts"][2]["nodes"] == ["Companies Act s.188"]


def test_map_runs_three_at_a_time_in_document_order_and_survives_a_failed_call(fake_refs, monkeypatch):
    chat, state = fake_chat_factory()
    monkeypatch.setattr(llm, "chat", chat)
    docs, _, _ = wide.breadth_retrieve("Q", CONCEPTS, FakeRetriever())
    events = []
    maps = wide.map_docs(docs, progress=events.append, workers=3)
    assert [m["doc_id"] for m in maps] == [d["doc_id"] for d in docs]
    assert state["calls"]["map"] == len(docs) and 1 < state["max_active"] <= 3
    by = {m["doc_id"]: m for m in maps}
    assert not by["d05"]["relevant"] and not by["d06"]["relevant"] and "map timeout" in by["d06"]["error"]
    assert by["d00"]["relevant"] and by["d00"]["cited"] == [1]
    assert [e["done"] for e in events] == list(range(1, len(docs) + 1)) and {e["of"] for e in events} == {20}


def test_each_map_call_asks_only_about_its_own_concept(fake_refs, monkeypatch):
    """The whole multi-framework question must never reach the map step (it made the model call the
    right chapter NOT RELEVANT)."""
    users = []

    def chat(messages, **kw):
        if messages[0]["content"].startswith(REDUCE_HEAD):
            return {"text": "x [1].", "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0, "finish_reason": "stop"}
        users.append(messages[-1]["content"])
        return {"text": "- rule [1]", "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0, "finish_reason": "stop"}

    monkeypatch.setattr(llm, "chat", chat)
    out = wide.run_wide("WHOLE QUESTION over AS, Ind AS and the Act?", CONCEPTS, FakeRetriever())
    queries = [c["query"] for c in CONCEPTS]
    assert len(users) >= 20 and not any("WHOLE QUESTION" in u for u in users)
    assert all(sum(q in u.split("===")[-1] for q in queries) == 1 for u in users)
    asked = {c["query"] for m in out["trace"]["maps"] for c in m["concepts"]}
    assert asked == set(queries)                                               # every concept is asked about


def test_assign_concepts_best_concept_plus_every_concept_it_leads():
    chunks = {f"{d}#{i}": {"doc_id": d} for d in "abc" for i in range(3)}
    docs = [{"doc_id": d} for d in "abc"]
    by_concept = [[["a#0", "b#0"]], [["b#0", "a#1"]], [["b#1", "c#0"]], [["zz"]]]
    chunks["zz"] = {"doc_id": "z"}                                             # found, but not kept
    wide.assign_concepts(docs, ["q1", "q2", "q3", "q4"], by_concept, chunks)
    assert [d["concepts"] for d in docs] == [["q1"], ["q2", "q3"], ["q3"]]


def test_map_doc_with_two_concepts_keeps_the_relevant_one(monkeypatch):
    def chat(messages, **kw):
        text = "NOT RELEVANT" if '"q1"' in messages[-1]["content"] else "- rule [2]"
        return {"text": text, "prompt_tokens": 2, "completion_tokens": 1, "finish_reason": "stop"}

    monkeypatch.setattr(llm, "chat", chat)
    ch = {"level": "CA Final", "subject": "S", "chapter": 1, "unit": None, "para": None, "text": "t", "doc_id": "a"}
    monkeypatch.setattr(wide, "citation_tag", lambda c: "[a]")
    m = wide.map_doc({"doc_id": "a", "chunks": [ch, ch], "concepts": ["q1", "q2"]})
    assert m["relevant"] and m["cited"] == [2] and m["extract"] == "About q2:\n- rule [2]" and m["tokens"] == 6
    assert m["concepts"] == [{"query": "q1", "relevant": False}, {"query": "q2", "relevant": True}]


def test_reduce_renumbers_extract_citations_into_one_source_list(fake_refs, monkeypatch):
    chat, state = fake_chat_factory()
    monkeypatch.setattr(llm, "chat", chat)
    docs, _, _ = wide.breadth_retrieve("Q", CONCEPTS, FakeRetriever())
    maps = wide.map_docs(docs)
    sources, blocks = wide.build_sources(docs, maps)
    relevant = [m for m in maps if m["relevant"]]
    assert len(sources) == len(relevant) == len(blocks) == 18             # 20 minus not relevant and failed
    assert "[2]" in blocks[1] and "[1]" not in blocks[1]                    # 2nd extract's [1] is global [2]
    assert all(s["chunk_id"].endswith("#1") for s in sources)


def test_run_wide_coverage_used_and_not_used_with_reasons(fake_refs, monkeypatch):
    chat, state = fake_chat_factory(cite=(1, 2, 3))
    monkeypatch.setattr(llm, "chat", chat)
    events = []
    out = wide.run_wide("Related parties across frameworks?", CONCEPTS, FakeRetriever(), progress=events.append)
    cov = out["trace"]["coverage"]
    assert cov["docs_found"] == 24 and cov["docs_mapped"] == 20 and len(cov["used"]) == 3
    assert {x["doc_id"] for x in cov["used"]} == {"d00", "d01", "d02"}
    reasons = {x["doc_id"]: x["reason"] for x in cov["not_used"]}
    assert reasons["d05"] == "not relevant to the question" and reasons["d06"] == "map call failed"
    assert sum(r == "relevant extract, not cited in the answer" for r in reasons.values()) == 15
    assert sum(r.startswith("ranked below the top") for r in reasons.values()) == 4
    assert [c["n"] for c in out["citations"]] == [1, 2, 3] and out["ungrounded_refs"] == ["Section 999"]
    assert "Coverage: 3 of 24 documents found were used" in out["answer"] and "Coverage:" in out["raw_answer"]
    assert [e["stage"] for e in events][-2:] == ["mapping", "reducing"]


def test_router_wide_takes_the_wide_path_other_routes_do_not(fake_refs, monkeypatch):
    chat, state = fake_chat_factory(route="wide")
    monkeypatch.setattr(llm, "chat", chat)
    out = agent.run("Q", FakeRetriever(), routed=True)
    assert out["trace"]["route"] == "wide" and state["calls"]["reduce"] == 1 and state["calls"]["answer"] == 0
    assert out["trace"]["concepts"] == CONCEPTS and state["calls"]["planner"] == 0      # wide: no plan() call

    for route, concepts in (("narrow", []), ("chain", []), ("wide", []), ("nonsense", CONCEPTS)):
        chat, state = fake_chat_factory(route=route, concepts=concepts)
        monkeypatch.setattr(llm, "chat", chat)
        out = agent.run("Q", FakeRetriever(), routed=True)
        expect = {"narrow": "narrow", "chain": "chain"}.get(route, "compositional")   # wide w/o concepts, unknown
        assert out["trace"]["route"] == expect and state["calls"]["reduce"] == 0 and state["calls"]["answer"] == 1
        assert state["calls"]["router"] == 1 and out["trace"]["concepts"] == []
        assert state["calls"]["planner"] == (0 if route == "narrow" else 1)                # narrow: the baseline


def test_unrouted_run_never_calls_the_router(monkeypatch):
    calls = []

    def chat(messages, **kw):
        calls.append(messages[0]["content"][:20])
        return {"text": "{}", "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0.0, "finish_reason": "stop"}
    monkeypatch.setattr(llm, "chat", chat)
    agent.run("Q", FakeRetriever(), answer=False)
    assert calls and not any(c.startswith(ROUTER_HEAD[:20]) for c in calls)


def _events(body):
    out = []
    for block in body.split("\n\n"):
        lines = [l for l in block.splitlines() if l and not l.startswith(":")]
        if lines:
            out.append((next(l[7:] for l in lines if l.startswith("event: ")),
                        json.loads(next(l[6:] for l in lines if l.startswith("data: ")))))
    return out


@pytest.mark.parametrize("on", [False, True])
def test_app_stream_wide_event_order_and_payload(fake_refs, monkeypatch, on):
    monkeypatch.setattr(config, "APP_QUALITY_PASS", on)
    chat, state = fake_chat_factory(cite=(1, 2))
    monkeypatch.setattr(llm, "chat", chat)
    with TestClient(app_mod.create_app(retriever=FakeRetriever(), system="phase5", router=True)) as c:
        assert c.get("/health").json()["router"] is True
        evs = _events(c.get("/ask/stream", params={"question": "Related parties across all frameworks?", "wide": True}).text)
    names = [e for e, _ in evs]
    assert names == (["started", "routing", "route"] + ["breadth_retrieving"] * 3 + ["docs_found"]
                     + ["mapping"] * 20 + ["reducing"] + ["verifying"] * on + ["done"])
    assert evs[2][1]["route"] == "wide" and evs[6][1] == {**evs[6][1], "found": 24, "mapped": 20}
    res = evs[-1][1]["result"]
    assert set(res) == {"answer", "citations", "unverified_refs", "coverage", "trace", "seconds", "fallback",
                        "answered_by"}
    assert res["answered_by"]["model"] == "claude-haiku-5-5"          # wide mode runs on Haiku alone
    assert res["coverage"]["docs_mapped"] == 20 and len(res["coverage"]["used"]) == 2
    assert res["unverified_refs"] == ["Section 999"] and "Coverage: 2 of 24" in res["answer"]
    assert all(set(x) == {"n", "label", "chunk_id", "snippet", "source"} for x in res["citations"])
    assert res["trace"]["route"] == "wide" and res["trace"]["system"] == "phase5"


def test_app_narrow_route_keeps_coverage_none(fake_refs, monkeypatch):
    chat, _ = fake_chat_factory(route="narrow", concepts=[])
    monkeypatch.setattr(llm, "chat", chat)
    with TestClient(app_mod.create_app(retriever=FakeRetriever(), system="phase4", router=True)) as c:
        res = c.post("/ask", json={"question": "What is AS 18?"}).json()
    assert res["coverage"] is None and res["trace"]["route"] == "narrow"


def test_eval_phase6_config_pins_router_and_wide_settings():
    import eval as ev

    p5, p6 = ev.run_config("phase5"), ev.run_config("phase6")
    assert p5["agent_prompts"] == p6["agent_prompts"] == "c030f29f4f"     # same PLANNER + SUFFICIENCY
    assert p6["router"] == {"prompt": p6["router"]["prompt"], "reasoning_effort": "low",
                            "max_tokens": config.ROUTER_MAX_TOKENS, "narrow": "baseline"} and "router" not in p5
    assert p6["wide"]["max_docs"] == config.WIDE_MAX_DOCS and "wide_prompts" in p6
    assert "wide_map" in p6["roles"] and "wide_map" not in p5["roles"] and "wide" not in p5


def test_wide_recall_is_scored_over_every_chunk_sent_to_the_map_step(fake_refs, monkeypatch):
    """eval.py scores recall on res["retrieved"]: for the wide path that must be every mapped chunk
    (20 docs x up to 3), not only the chunks the reduce step cited."""
    chat, state = fake_chat_factory(cite=(1,))
    monkeypatch.setattr(llm, "chat", chat)
    mapped = []
    real_map = wide.map_doc
    monkeypatch.setattr(wide, "map_doc", lambda doc: (mapped.extend(c["chunk_id"] for c in doc["chunks"]),
                                                      real_map(doc))[1])
    out = wide.run_wide("Related parties across frameworks?", CONCEPTS, FakeRetriever())
    assert sorted(out["retrieved"]) == sorted(mapped) and len(mapped) > len(out["sources_sent"])


def _recording_chat(route_name="narrow", cut_first=False):
    """Deterministic fake LLM that records every call (system prompt, user message, kwargs)."""
    calls = []

    def chat(messages, **kw):
        system = messages[0]["content"]
        calls.append({"system": system, "user": messages[-1]["content"], **kw})
        base = {"prompt_tokens": 3, "completion_tokens": 2, "seconds": 0.01, "finish_reason": "stop"}
        if system.startswith(ROUTER_HEAD):
            if cut_first and sum(c["system"].startswith(ROUTER_HEAD) for c in calls) == 1:
                return {**base, "text": '{"route": "wi', "finish_reason": "length"}
            return {**base, "text": json.dumps({"route": route_name, "concepts": []})}
        if system.startswith(PLANNER_HEAD):
            return {**base, "text": json.dumps({"sub_questions": [
                {"query": "AS 18 related party", "level": "CA Inter", "subjects": [], "framework": "AS"},
                {"query": "SA 550 procedures", "level": None, "subjects": [], "framework": None}]})}
        if system.startswith("You check whether"):
            return {**base, "text": json.dumps({"sub_questions": [
                {"id": 1, "covered": True}, {"id": 2, "covered": False, "missing": "related party audit SA 550"}]})}
        return {**base, "text": "Answer [1]."}
    return chat, calls


def test_narrow_route_makes_exactly_the_baseline_answer_call(fake_refs, monkeypatch):
    import answer as answer_mod

    chat, base_calls = _recording_chat()
    monkeypatch.setattr(llm, "chat", chat)
    r = FakeRetriever()
    chunks = r.retrieve("Related parties?", None, config.FINAL_K)
    base = answer_mod.generate("Related parties?", chunks)
    chat, calls = _recording_chat("narrow")
    monkeypatch.setattr(llm, "chat", chat)
    events = []
    out = agent.run("Related parties?", r, loop=True, routed=True, progress=events.append)
    assert calls[0]["system"].startswith(ROUTER_HEAD) and calls[1:] == base_calls and len(base_calls) == 1
    assert out["retrieved"] == [c["chunk_id"] for c in chunks] and out["answer"] == base["answer"]
    assert out["tokens"] == 5 + 5 and out["trace"]["route"] == "narrow" and "plan" not in out["trace"]
    assert [e["stage"] for e in events] == ["routing", "route", "retrieving", "answering"]


def test_hard_model_answers_every_route_but_narrow(fake_refs, monkeypatch):
    monkeypatch.setattr(config, "HARD_LLM_MODEL", "big-model")
    for route, big in (("narrow", False), ("chain", True)):
        chat, calls = _recording_chat(route)
        monkeypatch.setattr(llm, "chat", chat)
        agent.run("Q", FakeRetriever(), loop=True, routed=True)
        assert (calls[-1]["model"] == "big-model") is big and not any(c["model"] == "big-model" for c in calls[:-1])
    chat, calls = _recording_chat()
    monkeypatch.setattr(llm, "chat", chat)
    wide.run_wide("Q", CONCEPTS, FakeRetriever())
    assert calls[-1]["system"].startswith(REDUCE_HEAD) and calls[-1]["model"] == "big-model"


@pytest.mark.parametrize("route_name", ["compositional", "chain"])
def test_compositional_and_chain_routes_make_exactly_the_phase5_calls(fake_refs, monkeypatch, route_name):
    chat, p5_calls = _recording_chat(route_name)
    monkeypatch.setattr(llm, "chat", chat)
    p5 = agent.run("Related parties?", FakeRetriever(), loop=True)
    chat, p6_calls = _recording_chat(route_name)
    monkeypatch.setattr(llm, "chat", chat)
    p6 = agent.run("Related parties?", FakeRetriever(), loop=True, routed=True)
    assert p6_calls[0]["system"].startswith(ROUTER_HEAD)
    assert p6_calls[1:] == p5_calls and len(p5_calls) >= 3      # plan, sufficiency check(s), answer
    assert p6["retrieved"] == p5["retrieved"] and p6["answer"] == p5["answer"]
    assert p6["trace"]["route"] == route_name and "route" not in p5["trace"]
    assert p6["tokens"] == p5["tokens"] + 5                       # + the router call


def test_route_call_is_small_low_effort_and_retries_a_cut_reply(monkeypatch):
    chat, calls = _recording_chat("narrow")
    monkeypatch.setattr(llm, "chat", chat)
    r = agent.route("Q")
    assert len(calls) == 1 and calls[0]["reasoning_effort"] == "low" and calls[0]["token_floor"] is False
    assert calls[0]["max_tokens"] == config.ROUTER_MAX_TOKENS == 4000 and not r["retried_cut"]
    chat, calls = _recording_chat("narrow", cut_first=True)
    monkeypatch.setattr(llm, "chat", chat)
    r = agent.route("Q")
    assert len(calls) == 2 and "token_floor" not in calls[1] and r["retried_cut"] and r["route"] == "narrow"
    assert r["prompt_tokens"] == 6 and r["completion_tokens"] == 4


def test_planner_prompt_hash_unchanged():
    import hashlib
    assert hashlib.sha1((agent.PLANNER + agent.SUFFICIENCY).encode()).hexdigest()[:10] == "c030f29f4f"


def test_wide_mode_override_takes_the_wide_path_whatever_the_router_says(fake_refs, monkeypatch):
    seen = []
    chat, state = fake_chat_factory(route="narrow", concepts=[])         # router would say narrow, no concepts
    monkeypatch.setattr(llm, "chat", lambda m, **kw: (seen.append(m[-1]["content"]), chat(m, **kw))[1])
    out = agent.run("Related parties everywhere?", FakeRetriever(), wide=True)
    assert out["trace"]["route"] == "wide" and out["trace"]["route_forced"] is True
    assert out["trace"]["concepts"] == [{"query": "Related parties everywhere?"}]   # fallback: the question
    assert state["calls"]["planner"] == 0 and state["calls"]["reduce"] == 1
    assert seen[0].endswith(agent.WIDE_FORCED_NOTE)                      # only the user message changes


def test_app_wide_checkbox_forces_wide_on_phase5_without_router(fake_refs, monkeypatch):
    chat, state = fake_chat_factory(route="narrow", concepts=CONCEPTS)
    monkeypatch.setattr(llm, "chat", chat)
    with TestClient(app_mod.create_app(retriever=FakeRetriever(), system="phase5", router=False)) as c:
        h = c.get("/health").json()
        assert h["router"] is False and h["wide_mode"] is True
        plain = c.post("/ask", json={"question": "What is AS 18?"}).json()
        assert "route" not in plain["trace"] and state["calls"]["router"] == 0       # no router by default
        res = c.post("/ask", json={"question": "Related parties?", "wide": True}).json()
        evs = _events(c.get("/ask/stream", params={"question": "Related parties?", "wide": "true"}).text)
    assert res["trace"]["route"] == "wide" and res["coverage"]["docs_mapped"] == 20
    assert evs[0][1]["wide"] is True and evs[2][0] == "route" and evs[2][1]["forced"] is True
    assert evs[-1][0] == "done" and evs[-1][1]["result"]["coverage"] is not None


def test_app_router_is_on_by_default(monkeypatch):
    import importlib
    monkeypatch.delenv("ROUTER", raising=False)
    assert importlib.reload(config).APP_ROUTER is True
    monkeypatch.setenv("ROUTER", "0")
    assert importlib.reload(config).APP_ROUTER is False
    monkeypatch.delenv("ROUTER")
    importlib.reload(config)


def test_wide_final_answer_falls_back_to_haiku_in_the_app(fake_refs, monkeypatch):
    chat, state = fake_chat_factory()

    def guarded(messages, model=None, role=None, **kw):
        if model == "gemini-helium":                  # the guard allows optional models only for role "answer"
            raise llm.ProviderRefused("refused")
        return chat(messages, model=model, role=role, **kw)
    monkeypatch.setattr(llm, "chat", guarded)
    monkeypatch.setattr(config, "HARD_LLM_MODEL", "gemini-helium")
    with TestClient(app_mod.create_app(retriever=FakeRetriever(), system="phase5", router=True)) as c:
        res = c.post("/ask", json={"question": "Related parties across all frameworks?", "wide": True}).json()
    assert res["fallback"] == {"from": "gemini-helium", "to": "claude-haiku-5-5", "reason": "not_enabled"}
    assert res["citations"] and state["calls"]["reduce"] == 1
