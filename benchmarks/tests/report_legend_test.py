from benchmarks.report_legend import column_keys, linked_label, render_legend

PARSER = "https://github.com/eLifePathways/sciencebeam-parser"


class TestColumnKeys:
    def test_takes_the_first_letter_of_a_single_name(self):
        assert column_keys(["wapiti", "current"]) == ["W", "C"]

    def test_takes_up_to_three_initials(self):
        assert column_keys(["ScienceBeam all retrained extra", "Agentic LLM"]) == [
            "SAR", "AL",
        ]

    def test_splits_words_on_punctuation(self):
        assert column_keys(["grobid_crf", "llm_all"]) == ["GC", "LA"]

    def test_skips_versions_hashes_and_timestamps(self):
        assert column_keys([
            "grobid 0.9.1-crf (default)",
            "sciencebeam-parser:pr-802-f98179dd-20261109.1449 (delft_hub)",
        ]) == ["G", "SPP"]

    def test_leaves_the_profile_out_where_the_names_differ(self):
        assert column_keys(["GROBID 0.9.1 (non-DL)", "ScienceBeam (non-DL)"]) == ["G", "S"]

    def test_adds_the_profile_where_the_names_are_alike(self):
        assert column_keys([
            "sciencebeam-parser:main-4b436dd1-20261109.1013 (grobid_crf)",
            "sciencebeam-parser:manual-9d0a62fa-20261109.0959 on main (delft_hub)",
        ]) == ["SPM+GC", "SPM+DH"]

    def test_numbers_any_still_alike_in_declared_order(self):
        assert column_keys(["SB (PR)", "SB (PR)", "SB 0.1.x"]) == ["S+P", "S+P2", "S"]

    def test_falls_back_to_the_position_where_a_label_has_no_letters(self):
        assert column_keys(["0.1", "grobid"]) == ["V1", "G"]


class TestRenderLegend:
    def test_names_each_key_and_marks_the_reference(self):
        lines = render_legend(["grobid", "current"], primary=-1)
        assert "| G | grobid |  |" in lines
        assert "| C | current | reference (Δ X = this − X) |" in lines

    def test_marks_nothing_for_a_single_column(self):
        assert "reference" not in "\n".join(render_legend(["current"], primary=-1))

    def test_says_what_each_is_where_described(self):
        lines = render_legend(["grobid"], primary=0, described=[("grobid", "`grobid` 0.9")])
        assert "| G | grobid | `grobid` 0.9 |  |" in lines

    def test_names_the_format_of_each_column_where_they_differ(self):
        lines = render_legend(["main", "pr"], primary=-1, formats=["tei", "jats"])
        assert lines[0] == "|  | Variant | Scored on |  |"
        assert "| M | main | TEI |  |" in lines

    def test_leaves_the_format_out_where_every_column_shares_it(self):
        lines = render_legend(["main", "pr"], primary=-1, formats=["tei", "tei"])
        assert "Scored on" not in "\n".join(lines)


class TestLinkedLabel:
    def test_links_a_pull_requests_image_to_the_pull_request_and_its_commit(self):
        assert linked_label(
            "sciencebeam-parser:pr-895-d767c107-20261217.1539 (grobid_dl)"
        ) == (
            f"sciencebeam-parser:[pr-895]({PARSER}/pull/895)"
            f"-[d767c107]({PARSER}/commit/d767c107)-20261217.1539 (grobid_dl)"
        )

    def test_links_a_main_image_to_its_commit(self):
        assert linked_label(
            "sciencebeam-parser:main-ae8feea5-20261217.1448 (recommended)"
        ) == (
            f"sciencebeam-parser:main-[ae8feea5]({PARSER}/commit/ae8feea5)"
            "-20261217.1448 (recommended)"
        )

    def test_links_a_dispatched_image_stored_as_main_to_its_commit(self):
        assert linked_label(
            "sciencebeam-parser:manual-9d0a62fa-20261109.0959 on main (delft_hub)"
        ) == (
            f"sciencebeam-parser:manual-[9d0a62fa]({PARSER}/commit/9d0a62fa)"
            "-20261109.0959 on main (delft_hub)"
        )

    def test_links_a_grobid_version_to_its_release(self):
        assert linked_label("grobid 0.9.1-crf (default)") == (
            "grobid [0.9.1-crf](https://github.com/grobidOrg/grobid/releases/tag/0.9.1)"
            " (default)"
        )

    def test_leaves_a_label_naming_nothing_with_a_page_as_it_is(self):
        for label in [
            "jats-agentic-annotation qwen3.5-9b-rl-v5full-s20 (default)",
            "sciencebeam-parser:local (grobid_dl)",
            "main",
            "grobid",
        ]:
            assert linked_label(label) == label

    def test_links_the_variant_in_the_legend_but_not_the_key(self):
        lines = render_legend(
            [
                "grobid 0.9.1-crf (default)",
                "sciencebeam-parser:pr-895-d767c107-20261217.1539 (grobid_dl)",
            ],
            primary=-1,
        )
        assert lines[2].startswith("| G | grobid [0.9.1-crf](")
        assert lines[3].startswith("| SPP | sciencebeam-parser:[pr-895](")
