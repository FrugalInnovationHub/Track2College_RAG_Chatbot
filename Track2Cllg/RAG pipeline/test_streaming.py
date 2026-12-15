import asyncio
import json
import logging
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


sys.path.insert(0, str(Path(__file__).resolve().parent))

import safety_guardrail

with patch.dict(
    os.environ,
    {
        "API_KEY": "test-api-key",
        "RUNPOD_API_KEY": "test-runpod-key",
        "RUNPOD_ENDPOINT_URL": "https://api.runpod.ai/v2/test-endpoint/runsync",
    },
):
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=MagicMock()):
        with patch("transformers.AutoModel.from_pretrained", return_value=MagicMock()):
            with patch("qdrant_client.QdrantClient", return_value=MagicMock()):
                import api
                import query


class _StreamResponse:
    def __init__(self, value=None, lines=None):
        self.value = value
        self.lines = lines or []
        self.finished = False
        self.arrival_times = []

    def raise_for_status(self):
        pass

    def json(self):
        return self.value

    def iter_lines(self, chunk_size=512, decode_unicode=False):
        if chunk_size != 1:
            raise AssertionError("Expected low-latency line reads")
        if decode_unicode:
            raise AssertionError("Expected raw UTF-8 bytes")
        for line in self.lines:
            self.arrival_times.append(time.perf_counter())
            yield line
        self.finished = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if len(args) != 3:
            raise AssertionError("Unexpected context-manager exit arguments")
        return False


class RunpodStreamingTests(unittest.TestCase):
    def setUp(self):
        query._resolve_runpod_model_name.cache_clear()

    def test_prefers_native_vllm_sse_and_yields_each_completion_delta(self):
        model_response = _StreamResponse({"data": [{"id": "test-model"}]})
        stream = _StreamResponse(lines=[
            b'data: {"choices":[{"text":"Hello","finish_reason":null}]}',
            b'data: {"choices":[{"text":" world","finish_reason":null}]}',
            b'data: {"choices":[{"text":"","finish_reason":"stop"}]}',
            b"data: [DONE]",
        ])

        with patch.dict(os.environ, {"RUNPOD_MODEL_NAME": ""}):
            with patch.object(
                query.requests,
                "get",
                return_value=model_response,
            ) as get:
                with patch.object(
                    query.requests,
                    "post",
                    return_value=stream,
                ) as post:
                    chunks = list(query._call_runpod_stream("test prompt", max_tokens=24))

        self.assertEqual(chunks, ["Hello", " world"])
        self.assertTrue(get.call_args.args[0].endswith("/openai/v1/models"))
        self.assertTrue(post.call_args.args[0].endswith("/openai/v1/completions"))
        self.assertEqual(post.call_args.kwargs["json"]["model"], "test-model")
        self.assertTrue(post.call_args.kwargs["json"]["stream"])
        self.assertTrue(post.call_args.kwargs["stream"])
        self.assertEqual(post.call_args.kwargs["headers"]["Accept-Encoding"], "identity")
        self.assertEqual(get.call_count, 1)

    def test_native_vllm_stream_yields_before_reading_later_events(self):
        model_response = _StreamResponse({"data": [{"id": "test-model"}]})
        stream = _StreamResponse(lines=[
            b'data: {"choices":[{"text":"first","finish_reason":null}]}',
            b'data: {"choices":[{"text":" second","finish_reason":null}]}',
            b"data: [DONE]",
        ])

        with patch.dict(os.environ, {"RUNPOD_MODEL_NAME": ""}):
            with patch.object(query.requests, "get", return_value=model_response):
                with patch.object(query.requests, "post", return_value=stream):
                    chunks = query._call_runpod_stream("test prompt", max_tokens=24)
                    first_chunk = next(chunks)
                    first_yield_time = time.perf_counter()
                    self.assertEqual(first_chunk, "first")
                    self.assertEqual(len(stream.arrival_times), 1)
                    self.assertLessEqual(stream.arrival_times[0], first_yield_time)
                    self.assertFalse(stream.finished)
                    chunks.close()

    def test_native_vllm_stream_preserves_utf8_text(self):
        model_response = _StreamResponse({"data": [{"id": "test-model"}]})
        special_text = "FAFSA’s • café — student aid"
        stream = _StreamResponse(lines=[
            ("data: " + json.dumps(
                {"choices": [{"text": special_text, "finish_reason": None}]},
                ensure_ascii=False,
            )).encode("utf-8"),
            b'data: {"choices":[{"text":"","finish_reason":"stop"}]}',
            b"data: [DONE]",
        ])

        with patch.dict(os.environ, {"RUNPOD_MODEL_NAME": ""}):
            with patch.object(query.requests, "get", return_value=model_response):
                with patch.object(query.requests, "post", return_value=stream):
                    chunks = list(query._call_runpod_stream("test prompt", max_tokens=24))

        self.assertEqual("".join(chunks), special_text)

    def test_model_discovery_timeout_has_an_actionable_message(self):
        with patch.dict(os.environ, {"RUNPOD_MODEL_NAME": ""}):
            with patch.object(
                query.requests,
                "get",
                side_effect=query.requests.Timeout("read timed out"),
            ):
                with self.assertRaisesRegex(
                    TimeoutError,
                    "RunPod vLLM model endpoint to start",
                ):
                    query._resolve_runpod_model_name()

    def test_vllm_stream_timeout_has_an_actionable_message(self):
        model_response = _StreamResponse({"data": [{"id": "test-model"}]})
        with patch.dict(os.environ, {"RUNPOD_MODEL_NAME": ""}):
            with patch.object(query.requests, "get", return_value=model_response):
                with patch.object(
                    query.requests,
                    "post",
                    side_effect=query.requests.Timeout("read timed out"),
                ):
                    with self.assertRaisesRegex(
                        TimeoutError,
                        "RunPod vLLM stream",
                    ):
                        list(query._call_runpod_stream("test prompt", max_tokens=24))

    def test_search_collection_returns_institution_metadata(self):
        payload = {
            "text": "admissions information",
            "doc_id": "doc-1",
            "chunk_id": "chunk-1",
            "url": "https://admission.ucla.edu/",
            "source": "web",
            "institution_name": "University of California Los Angeles",
            "institution_key": "ucla.edu",
            "institution_type": "university",
            "state": "CA",
        }
        point = SimpleNamespace(payload=payload, score=0.9)
        with patch.object(
            query.client,
            "query_points",
            return_value=SimpleNamespace(points=[point]),
        ):
            result = query.search_collection([], 1)

        self.assertEqual(result["metadatas"][0][0]["institution_name"], payload["institution_name"])
        self.assertEqual(result["metadatas"][0][0]["institution_key"], "ucla.edu")

    def test_search_collection_normalizes_null_url(self):
        point = SimpleNamespace(
            payload={"text": "admissions information", "url": None},
            score=0.9,
        )
        with patch.object(
            query.client,
            "query_points",
            return_value=SimpleNamespace(points=[point]),
        ):
            result = query.search_collection([], 1)

        self.assertEqual(result["metadatas"][0][0]["url"], "")

    def test_context_and_source_formatters_tolerate_null_urls(self):
        results = {
            "documents": [["Retrieved passage"]],
            "metadatas": [[{"url": None}]],
            "distances": [[0.1]],
        }

        context, sources = query.format_context(results)

        self.assertIn("Retrieved passage", context)
        self.assertEqual(sources, [])
        self.assertEqual(query._top_sources_from_results(results), [])

    def test_submits_streaming_job_and_ignores_duplicate_sequence(self):
        submission = _StreamResponse({"id": "job-1"})
        stream = _StreamResponse(lines=[
            b'[{"metrics":{"stream_index":1},"output":{"text":["Hello"]}}]',
            b'[{"metrics":{"stream_index":1},"output":{"text":["Hello"]}}]',
            b'[{"metrics":{"stream_index":2},"output":{"text":[" world"]}}]',
        ])
        final_status = _StreamResponse({
            "status": "COMPLETED",
            "output": {"text": ["Hello world"]},
        })

        with patch.object(query.requests, "post", return_value=submission) as post:
            with patch.object(
                query.requests,
                "get",
                side_effect=[stream, final_status],
            ) as get:
                chunks = list(query._call_runpod_job_stream("test prompt"))

        self.assertEqual("".join(chunks), "Hello world")
        self.assertTrue(post.call_args.args[0].endswith("/run"))
        self.assertTrue(post.call_args.kwargs["json"]["input"]["stream"])
        self.assertTrue(get.call_args_list[0].args[0].endswith("/stream/job-1"))
        self.assertEqual(
            get.call_args_list[0].kwargs["headers"]["Accept-Encoding"],
            "identity",
        )
        self.assertTrue(get.call_args_list[1].args[0].endswith("/status/job-1"))

    def test_job_stream_preserves_utf8_text(self):
        special_text = "FAFSA’s • café — student aid"
        stream = _StreamResponse(lines=[
            json.dumps(
                {"sequence": 1, "output": {"text": [special_text]}},
                ensure_ascii=False,
            ).encode("utf-8"),
        ])
        final_status = _StreamResponse({
            "status": "COMPLETED",
            "output": {"text": [special_text]},
        })

        with patch.object(query.requests, "post", return_value=_StreamResponse({"id": "job-utf8"})):
            with patch.object(
                query.requests,
                "get",
                side_effect=[stream, final_status],
            ):
                chunks = list(query._call_runpod_job_stream("test prompt"))

        self.assertEqual("".join(chunks), special_text)

    def test_first_token_is_yielded_before_runpod_stream_closes(self):
        stream = _StreamResponse(lines=[
            b'{"sequence":1,"output":{"choices":[{"text":"FA"}]}}',
            b'{"sequence":2,"output":{"choices":[{"text":"FSA"}]}}',
        ])

        with patch.object(query.requests, "post", return_value=_StreamResponse({"id": "job-fast"})):
            with patch.object(query.requests, "get", return_value=stream):
                chunks = query._call_runpod_job_stream("test prompt")
                self.assertEqual(next(chunks), "FA")
                self.assertFalse(stream.finished)
                chunks.close()

    def test_completed_stream_uses_full_status_output(self):
        partial_sse = (
            'data: {"choices":[{"text":"FA"}]}\n\n'
        )
        stream = _StreamResponse(lines=[
            json.dumps({"status": "COMPLETED", "output": partial_sse}).encode()
        ])
        final_status = _StreamResponse({
            "status": "COMPLETED",
            "output": {"choices": [{"text": "FAFSA is federal student aid."}]},
        })

        with patch.object(query.requests, "post", return_value=_StreamResponse({"id": "job-2"})):
            with patch.object(
                query.requests,
                "get",
                side_effect=[stream, final_status],
            ):
                chunks = list(query._call_runpod_job_stream("test prompt"))

        self.assertEqual("".join(chunks), "FAFSA is federal student aid.")

    def test_extracts_text_from_aggregated_openai_sse_chunks(self):
        chunks = [
            'data: {"choices":[{"text":"FA"}]}\n\n',
            'data: {"choices":[{"text":"FSA"}]}\n\n',
            "data: [DONE]\n\n",
        ]

        self.assertEqual(query._extract_vllm_text(chunks), "FAFSA")

    def test_extracts_aggregated_worker_chunks_without_trimming_formatting(self):
        output = [
            {"output": {"text": ["FAFSA applications "]}},
            {"output": {"text": ["can be submitted online.\n\n• Complete the form.\n• Sign it."]}},
        ]

        self.assertEqual(
            query._extract_vllm_text(output),
            "FAFSA applications can be submitted online.\n\n• Complete the form.\n• Sign it.",
        )

    def test_answer_header_removal_preserves_markdown_indentation(self):
        chunks = query._iter_answer_text_chunks(iter([
            "Answer:\n  • first item\n\n  • second item\n\nSources:",
        ]))

        self.assertEqual(
            "".join(chunks),
            "  • first item\n\n  • second item",
        )

    def test_only_streams_answer_text_before_sources(self):
        chunks = query._iter_answer_text_chunks(iter([
            "Answer:\nThis answer", " is safe.\n", "Sources:", "\n- https://bad.example",
        ]))

        self.assertEqual("".join(chunks), "This answer is safe.")

    def test_short_answer_is_emitted_before_stream_completion(self):
        chunks = query._iter_answer_text_chunks(iter(["Answer:\nShort answer."]))

        self.assertEqual(next(chunks), "Short answer.")

    def test_streamed_generation_keeps_source_validation(self):
        results = {
            "documents": [["admissions details"]],
            "metadatas": [[{"url": "https://valid.example/admissions"}]],
            "distances": [[0.1]],
        }
        completion = (
            "Answer:\nAdmissions are open.\n\nSources:\n"
            "- https://valid.example/admissions\n"
            "- https://invalid.example/fabricated\n\n"
            "Follow-up Questions you might have:\nQ1. What is the deadline?"
        )
        with patch.object(query, "get_query_embedding", return_value=[]):
            with patch.object(query, "search_collection", return_value=results):
                with patch.object(query, "_call_runpod_stream", return_value=iter([completion])):
                    events = list(query.generate_answer_stream("admissions help"))

        streamed_text = "".join(value for event, value in events if event == "token")
        final_answer = next(value[0] for event, value in events if event == "complete")
        self.assertIn("Admissions are open.", streamed_text)
        self.assertIn("https://valid.example/admissions", final_answer)
        self.assertNotIn("https://invalid.example/fabricated", final_answer)

    def test_crisis_resource_url_is_allowed_by_source_validation(self):
        resource_url = "https://findahelpline.com/"
        _, sources, _ = query._parse_llm_output(
            (
                "Answer:\nPlease reach out for support.\n\n"
                f"Sources:\n- {resource_url}\n\n"
                "Follow-up Questions you might have:\n"
            ),
            fallback_sources=[],
            context_urls=set(),
        )

        self.assertEqual(sources, [resource_url])

    def test_retrieval_preserves_top_k_results_for_specific_university(self):
        results = {
            "documents": [["MIT admissions passage"]],
            "metadatas": [[{
                "institution_name": "Unmapped legacy label",
                "url": "https://mit.edu/admissions",
            }]],
            "distances": [[0.1]],
        }
        with patch.object(query, "get_query_embedding", return_value=[]):
            with patch.object(query, "search_collection", return_value=results) as search:
                retrieved = query._retrieve_context("What are the admission requirements for MIT?")

        self.assertIs(retrieved, results)
        search.assert_called_once_with([], query.TOP_K)

    def test_named_university_query_with_retrieved_context_reaches_llm(self):
        source_url = "https://mit.edu/admissions"
        passage = "MIT offers undergraduate admissions information."
        results = {
            "documents": [[passage]],
            "metadatas": [[{
                "institution_name": "Unmapped legacy label",
                "url": source_url,
            }]],
            "distances": [[0.1]],
        }
        completion = (
            f"Answer:\n{passage}\n\nSources:\n- {source_url}\n\n"
            "Follow-up Questions you might have:\n"
            "Q1. Where can I find more details?"
        )

        with patch.object(query, "get_query_embedding", return_value=[]):
            with patch.object(query, "search_collection", return_value=results):
                with patch.object(
                    query,
                    "_call_runpod_stream",
                    return_value=iter([completion]),
                ) as runpod:
                    events = list(
                        query.generate_answer_stream(
                            "what're admission requirements for MIT?"
                        )
                    )

        runpod.assert_called_once()
        final_answer = next(value[0] for event, value in events if event == "complete")
        self.assertIn(passage, final_answer)
        self.assertNotEqual(final_answer, query.OUT_OF_SCOPE_RESPONSE)

    def test_low_relevance_context_uses_existing_scope_check(self):
        results = {
            "documents": [["A loosely related passage"]],
            "metadatas": [[{"url": "https://example.edu/"}]],
            "distances": [[0.9]],
        }

        self.assertTrue(query._is_out_of_scope(results))

    def test_chat_stream_emits_sse_completion_contract(self):
        answer = (
            "Answer:\nA streamed answer\n\n• bullet\n\nSources:\n- https://example.edu\n\n"
            "Follow-up Questions you might have:\nQ1. More?"
        )
        events = iter([
            ("token", "A streamed "),
            ("token", "answer\n\n• bullet"),
            ("complete", (answer, ["https://example.edu"])),
        ])
        with patch.object(api, "_generate_answer_stream_backend", return_value=events):
            response = asyncio.run(
                api.chat_stream(api.ChatRequest(query="question", session_id="stream-test"))
            )

            async def read_body():
                parts = [
                    part.decode() if isinstance(part, bytes) else part
                    async for part in response.body_iterator
                ]
                return "".join(parts)

            body = asyncio.run(read_body())
        self.assertIn("event: start", body)
        self.assertIn("event: token", body)
        self.assertIn("event: complete", body)
        self.assertIn('"sources": ["https://example.edu"]', body)
        token_data = [
            json.loads(frame.split("data:", 1)[1].strip())["text"]
            for frame in body.split("\n\n")
            if frame.startswith("event: token")
        ]
        self.assertEqual("".join(token_data), "A streamed answer\n\n• bullet")
        api._session_store.pop("stream-test", None)

    def test_chat_returns_exact_crisis_response_without_rag(self):
        with patch.object(safety_guardrail, "_moderation_detects_crisis", return_value=None):
            with patch.object(query, "_retrieve_context") as retrieve:
                response = asyncio.run(
                    api.chat(
                        api.ChatRequest(
                            query="I want to kill myself.",
                            session_id="chat-crisis",
                        )
                    )
                )

        self.assertEqual(response.answer, safety_guardrail.CRISIS_RESPONSE)
        self.assertEqual(response.raw_response, safety_guardrail.CRISIS_RESPONSE)
        self.assertEqual(response.sources, [])
        retrieve.assert_not_called()
        self.assertEqual(
            api._session_store["chat-crisis"][-1]["bot"],
            safety_guardrail.CRISIS_RESPONSE,
        )
        api._session_store.pop("chat-crisis", None)

    def test_chat_stream_emits_exact_crisis_response_without_rag(self):
        with patch.object(safety_guardrail, "_moderation_detects_crisis", return_value=None):
            with patch.object(query, "_retrieve_context") as retrieve:
                response = asyncio.run(
                    api.chat_stream(
                        api.ChatRequest(
                            query="I want to kill myself.",
                            session_id="stream-crisis",
                        )
                    )
                )

                async def read_body():
                    parts = [
                        part.decode() if isinstance(part, bytes) else part
                        async for part in response.body_iterator
                    ]
                    return "".join(parts)

                body = asyncio.run(read_body())

        token_data = [
            json.loads(frame.split("data:", 1)[1].strip())["text"]
            for frame in body.split("\n\n")
            if frame.startswith("event: token")
        ]
        complete = next(
            json.loads(frame.split("data:", 1)[1].strip())
            for frame in body.split("\n\n")
            if frame.startswith("event: complete")
        )
        self.assertEqual(token_data, [safety_guardrail.CRISIS_RESPONSE])
        self.assertEqual(complete["answer"], safety_guardrail.CRISIS_RESPONSE)
        self.assertEqual(complete["raw_response"], safety_guardrail.CRISIS_RESPONSE)
        self.assertEqual(complete["sources"], [])
        retrieve.assert_not_called()
        api._session_store.pop("stream-crisis", None)

    def test_analyze_returns_crisis_response_without_inference(self):
        with patch.object(safety_guardrail, "_moderation_detects_crisis", return_value=None):
            with patch.object(query, "_retrieve_context") as retrieve:
                response = asyncio.run(
                    api.analyze(
                        api.AnalyzeRequest(question="I want to kill myself."),
                        authorization="Bearer test-api-key",
                    )
                )

        self.assertEqual(response.answer, safety_guardrail.CRISIS_RESPONSE)
        retrieve.assert_not_called()

    def test_chat_stream_reports_generation_errors_as_sse(self):
        def fail_generation(query_text, conversation_history=None):
            if query_text and conversation_history == []:
                raise RuntimeError("Runpod unavailable")
            yield "complete", ("", [])

        with patch.object(api, "_generate_answer_stream_backend", fail_generation):
            with self.assertLogs("api", level="ERROR") as captured_logs:
                response = asyncio.run(
                    api.chat_stream(api.ChatRequest(query="question", session_id="stream-error"))
                )

                async def read_body():
                    parts = [
                        part.decode() if isinstance(part, bytes) else part
                        async for part in response.body_iterator
                    ]
                    return "".join(parts)

                body = asyncio.run(read_body())

        self.assertIn("event: error", body)
        self.assertIn("temporarily unavailable", body)
        self.assertNotIn("Runpod unavailable", body)
        self.assertTrue(any("Runpod unavailable" in record for record in captured_logs.output))
        self.assertNotIn("event: complete", body)
        api._session_store.pop("stream-error", None)

    def test_chat_http_error_does_not_expose_internal_exception(self):
        with patch.object(api, "_generate_answer_backend", side_effect=RuntimeError("private backend detail")):
            with self.assertLogs("api", level="ERROR"):
                with self.assertRaises(api.HTTPException) as raised:
                    asyncio.run(
                        api.chat(api.ChatRequest(query="question", session_id="chat-error"))
                    )

        self.assertEqual(raised.exception.status_code, 500)
        self.assertNotIn("private backend detail", raised.exception.detail)
        self.assertIn("temporarily unavailable", raised.exception.detail)
        api._session_store.pop("chat-error", None)

    def test_internal_log_records_never_enter_sse_payload(self):
        answer = "A user-facing answer."

        def generate_with_internal_warning(query_text, conversation_history=None):
            logging.getLogger("query").warning("internal warning must remain in logs")
            yield "token", answer
            yield "complete", (answer, [])

        with patch.object(api, "_generate_answer_stream_backend", generate_with_internal_warning):
            with self.assertLogs("query", level="WARNING"):
                response = asyncio.run(
                    api.chat_stream(api.ChatRequest(query="question", session_id="stream-log"))
                )

                async def read_body():
                    return "".join(
                        [
                            part.decode() if isinstance(part, bytes) else part
                            async for part in response.body_iterator
                        ]
                    )

                body = asyncio.run(read_body())

        self.assertIn(answer, body)
        self.assertNotIn("internal warning", body)
        api._session_store.pop("stream-log", None)

    def test_sse_round_trips_utf8_bullets_and_apostrophes(self):
        special_text = "FAFSA’s • café — a student's aid"
        events = iter([
            ("token", special_text),
            ("complete", (special_text, ["https://studentaid.gov"])),
        ])
        with patch.object(api, "_generate_answer_stream_backend", return_value=events):
            response = asyncio.run(
                api.chat_stream(api.ChatRequest(query="question", session_id="stream-utf8"))
            )

            async def read_body():
                parts = [
                    part.decode("utf-8") if isinstance(part, bytes) else part
                    async for part in response.body_iterator
                ]
                return "".join(parts)

            body = asyncio.run(read_body())

        token_data = [
            json.loads(frame.split("data:", 1)[1].strip())["text"]
            for frame in body.split("\n\n")
            if frame.startswith("event: token")
        ]
        self.assertEqual(token_data, [special_text])
        self.assertIn(special_text, body)
        api._session_store.pop("stream-utf8", None)


if __name__ == "__main__":
    unittest.main()
