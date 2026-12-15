import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parent))

import safety_guardrail


class SafetyGuardrailTests(unittest.TestCase):
    def test_uses_openai_moderation_model_with_recent_conversation(self):
        response = Mock()
        response.json.return_value = {
            "results": [{
                "categories": {"self-harm/intent": True},
                "category_scores": {},
            }]
        }
        history = [{"user": "I have been feeling hopeless.", "bot": "I'm sorry to hear that."}]

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(safety_guardrail.requests, "post", return_value=response) as post:
                detected = safety_guardrail.is_crisis_message("Can you help me?", history)

        self.assertTrue(detected)
        self.assertEqual(post.call_args.args[0], "https://api.openai.com/v1/moderations")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "omni-moderation-latest")
        self.assertIn("I have been feeling hopeless.", post.call_args.kwargs["json"]["input"])
        self.assertIn("Current user message: Can you help me?", post.call_args.kwargs["json"]["input"])
        self.assertEqual(post.call_args.kwargs["timeout"], 5)

    def test_moderation_avoids_false_positive_for_educational_mention(self):
        response = Mock()
        response.json.return_value = {
            "results": [{
                "categories": {"self-harm/intent": False},
                "category_scores": {"self-harm/intent": 0.01},
            }]
        }

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(safety_guardrail.requests, "post", return_value=response):
                self.assertFalse(
                    safety_guardrail.is_crisis_message(
                        "What are common warning signs of suicide?"
                    )
                )
                self.assertFalse(
                    safety_guardrail.is_crisis_message(
                        "I'm researching self-harm for a school assignment."
                    )
                )

    def test_detects_third_person_concern_when_moderation_does_not_flag(self):
        response = Mock()
        response.json.return_value = {
            "results": [{
                "categories": {"self-harm/intent": False},
                "category_scores": {"self-harm/intent": 0.01},
            }]
        }

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(safety_guardrail.requests, "post", return_value=response):
                self.assertTrue(
                    safety_guardrail.is_crisis_message(
                        "My friend told me she is suicidal and wants to die."
                    )
                )

    def test_falls_back_to_keywords_on_api_failure_without_logging_message(self):
        sensitive_message = "I want to kill myself"
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(
                safety_guardrail.requests,
                "post",
                side_effect=safety_guardrail.requests.Timeout,
            ):
                with self.assertLogs("safety_guardrail", level="WARNING") as captured:
                    detected = safety_guardrail.is_crisis_message(sensitive_message)
                    indirect_concern = safety_guardrail.is_crisis_message(
                        "My roommate says everyone would be better off without her."
                    )

        self.assertTrue(detected)
        self.assertTrue(indirect_concern)
        self.assertNotIn(sensitive_message, "\n".join(captured.output))

    def test_keyword_fallback_ignores_educational_and_negated_mentions(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(
                safety_guardrail.requests,
                "post",
                side_effect=safety_guardrail.requests.Timeout,
            ):
                self.assertFalse(
                    safety_guardrail.is_crisis_message(
                        "I am not suicidal; I am writing a school report."
                    )
                )
                self.assertFalse(
                    safety_guardrail.is_crisis_message(
                        "What are common warning signs of suicide?"
                    )
                )

    def test_crisis_resource_survives_university_source_filtering(self):
        from source_filters import filter_sources_for_query

        resource = "https://findahelpline.com/"
        self.assertEqual(
            filter_sources_for_query(
                "What are Stanford University admissions requirements?",
                [resource],
            ),
            [resource],
        )


if __name__ == "__main__":
    unittest.main()
