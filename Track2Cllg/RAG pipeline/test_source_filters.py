import unittest

from source_filters import (
    extract_institution_phrase,
    filter_sources_for_query,
    institution_key_from_url,
    institution_matches_metadata,
    should_omit_sources_section,
)


class SourceFilterTests(unittest.TestCase):
    def test_filters_sources_to_named_university(self) -> None:
        query = "What are the UCLA transfer admission requirements?"
        sources = [
            "https://admission.ucla.edu/apply/transfer",
            "https://admission.lmu.edu/apply",
            "https://studentaid.gov/apply-for-aid/fafsa/filling-out",
        ]

        self.assertEqual(
            filter_sources_for_query(query, sources),
            ["https://admission.ucla.edu/apply/transfer"],
        )

    def test_keeps_general_sources_when_query_is_not_university_specific(self) -> None:
        query = "How do I apply for financial aid?"
        sources = [
            "https://admission.ucla.edu/apply/transfer",
            "https://studentaid.gov/apply-for-aid/fafsa/filling-out",
        ]

        self.assertEqual(filter_sources_for_query(query, sources), sources)

    def test_omits_sources_when_university_query_has_no_match(self) -> None:
        query = "What are the UCLA transfer admission requirements?"
        sources = [
            "https://admission.lmu.edu/apply",
            "https://studentaid.gov/apply-for-aid/fafsa/filling-out",
        ]

        self.assertTrue(should_omit_sources_section(query, sources))

    def test_lowercase_university_name_is_detected(self) -> None:
        query = "what are the santa clara university transfer deadlines?"
        sources = [
            "https://admission.ucla.edu/apply/transfer",
            "https://www.westmont.edu/liberal-studies",
        ]

        self.assertTrue(should_omit_sources_section(query, sources))

    def test_matches_university_acronym_from_phrase(self) -> None:
        query = "What deadlines does University of California Los Angeles have?"
        sources = [
            "https://admission.ucla.edu/apply",
            "https://admission.lmu.edu/apply",
        ]

        self.assertEqual(
            filter_sources_for_query(query, sources),
            ["https://admission.ucla.edu/apply"],
        )

    def test_does_not_match_another_uc_campus_by_shared_system_name(self) -> None:
        query = "What are the University of California Los Angeles deadlines?"

        self.assertTrue(
            institution_matches_metadata(
                query,
                {"institution_key": "ucla.edu"},
            )
        )
        self.assertFalse(
            institution_matches_metadata(
                query,
                {"institution_key": "ucsd.edu"},
            )
        )

    def test_matches_acronym_to_full_institution_metadata(self) -> None:
        self.assertTrue(
            institution_matches_metadata(
                "What are UCLA transfer deadlines?",
                {"institution_name": "University of California Los Angeles"},
            )
        )

    def test_matches_uc_campus_name_to_its_domain(self) -> None:
        self.assertTrue(
            institution_matches_metadata(
                "What are admissions deadlines at UC Irvine?",
                {"url": "https://admissions.uci.edu/"},
            )
        )

    def test_sjsu_query_with_contractions_matches_domain(self) -> None:
        question = "what're major's offered by san jose state university?"

        self.assertEqual(
            extract_institution_phrase(question),
            "san jose state university",
        )
        self.assertTrue(
            institution_matches_metadata(
                question,
                {"url": "https://www.sjsu.edu/faso"},
            )
        )

    def test_mixed_case_university_name_is_extracted_after_query_filler(self) -> None:
        question = "what're admission requirements for Western michigan university?"

        self.assertEqual(
            extract_institution_phrase(question),
            "western michigan university",
        )
        self.assertTrue(
            institution_matches_metadata(
                question,
                {"institution_name": "Western Michigan University"},
            )
        )

    def test_lowercase_university_query_matches_its_domain(self) -> None:
        question = "what are the santa clara university transfer deadlines?"
        source = "https://www.scu.edu/admission/"

        self.assertEqual(extract_institution_phrase(question), "santa clara university")
        self.assertEqual(filter_sources_for_query(question, [source]), [source])

    def test_fafsa_is_not_mistaken_for_a_university(self) -> None:
        question = "What are the FAFSA requirements for college?"

        self.assertEqual(extract_institution_phrase(question), "")

    def test_derives_institution_key_from_edu_subdomain(self) -> None:
        self.assertEqual(
            institution_key_from_url("https://admission.scu.edu/apply"),
            "scu.edu",
        )

    def test_detects_short_university_acronym_query(self) -> None:
        query = "what're courses offered by SCU?"
        sources = [
            "https://catalog.ucsd.edu/curric/VIS-ug.html",
            "https://catalog.ucsd.edu/curric/CGS-ug.html",
            "https://www.westmont.edu/liberal-studies",
        ]

        self.assertTrue(should_omit_sources_section(query, sources))
        self.assertFalse(
            should_omit_sources_section(
                query,
                ["https://www.scu.edu/academics/undergraduate-programs/"],
            )
        )


if __name__ == "__main__":
    unittest.main()