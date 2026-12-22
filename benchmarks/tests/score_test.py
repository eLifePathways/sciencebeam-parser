# pylint: disable=too-many-lines
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest
import yaml

from benchmarks.judge_setup import prepare_judge
from benchmarks.report_budget import COMMENT_BUDGET
from benchmarks.score import (
    _build_field_pair_by,
    _build_field_sources,
    _doc_scores_from_dict,
    _f1_from_aggregated,
    _summarise_documents,
    _score_pair,
    _build_field_measures,
    _build_field_scoring_types,
    _doc_scores_to_dict,
    _match_to_prf,
    _render_report,
    run_score,
)


class TestMatchToPrf:
    def test_should_return_zeros_when_all_zero(self):
        result = _match_to_prf({"true_positive": 0, "false_positive": 0, "false_negative": 0})
        assert result == {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    def test_should_return_perfect_score_when_tp_only(self):
        result = _match_to_prf({"true_positive": 5, "false_positive": 0, "false_negative": 0})
        assert result == {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    def test_should_compute_precision_recall_f1(self):
        result = _match_to_prf({"true_positive": 2, "false_positive": 2, "false_negative": 2})
        assert result["precision"] == 0.5
        assert result["recall"] == 0.5
        assert result["f1"] == 0.5

    def test_should_handle_missing_keys(self):
        result = _match_to_prf({})
        assert result == {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    def test_should_handle_zero_precision_recall(self):
        result = _match_to_prf({"true_positive": 0, "false_positive": 1, "false_negative": 1})
        assert result["precision"] == 0.0
        assert result["recall"] == 0.0
        assert result["f1"] == 0.0


class TestBuildFieldMeasures:
    def test_should_use_default_for_all_fields_when_no_per_field(self):
        result = _build_field_measures(["title", "abstract"], ["levenshtein"], {})
        assert result == {"title": ["levenshtein"], "abstract": ["levenshtein"]}

    def test_should_use_per_field_methods_override_when_present(self):
        result = _build_field_measures(
            ["title", "abstract"],
            ["levenshtein"],
            {"title": {"methods": ["exact", "levenshtein"]}},
        )
        assert result == {"title": ["exact", "levenshtein"], "abstract": ["levenshtein"]}

    def test_should_use_default_when_per_field_has_no_methods_key(self):
        result = _build_field_measures(
            ["title"], ["levenshtein"], {"title": {"type": "ulist"}}
        )
        assert result == {"title": ["levenshtein"]}

    def test_should_ignore_per_field_keys_not_in_field_names(self):
        result = _build_field_measures(
            ["abstract"], ["levenshtein"], {"title": {"methods": ["exact"]}}
        )
        assert result == {"abstract": ["levenshtein"]}


class TestBuildFieldScoringTypes:
    def test_should_use_default_for_all_fields_when_no_per_field(self):
        result = _build_field_scoring_types(["title", "abstract"], "string", {})
        assert result == {"title": "string", "abstract": "string"}

    def test_should_use_per_field_type_when_present(self):
        result = _build_field_scoring_types(
            ["title", "author_full_names"],
            "string",
            {"author_full_names": {"type": "ulist"}},
        )
        assert result == {"title": "string", "author_full_names": "ulist"}

    def test_should_use_default_when_per_field_has_no_type_key(self):
        result = _build_field_scoring_types(
            ["title"], "string", {"title": {"methods": ["exact"]}}
        )
        assert result == {"title": "string"}

    def test_should_ignore_per_field_keys_not_in_field_names(self):
        result = _build_field_scoring_types(
            ["abstract"], "string", {"title": {"type": "ulist"}}
        )
        assert result == {"abstract": "string"}

    def test_should_give_the_linked_field_its_own_type_whatever_the_config_says(self):
        result = _build_field_scoring_types(
            ["title", "affiliation_linked"],
            "string",
            {"affiliation_linked": {"type": "partial_ulist"}},
        )
        assert result == {"title": "string", "affiliation_linked": "linked"}

    def test_should_give_the_citation_field_the_linked_type(self):
        result = _build_field_scoring_types(["citation_link_counts"], "string", {})
        assert result == {"citation_link_counts": "linked"}


class TestDocScoresToDict:
    def _make_score(self, field, method, tp, fp=0, fn=0, scoring_type="string"):
        return {
            "field_name": field,
            "scoring_type": scoring_type,
            "scoring_method": method,
            "match_score": {"true_positive": tp, "false_positive": fp, "false_negative": fn},
        }

    def test_should_reshape_flat_list_to_nested_dict(self):
        result = _doc_scores_to_dict([self._make_score("title", "exact", tp=1)])
        assert result == {
            "title": {
                "scoring_type": "string",
                "exact": {
                    "true_positive": 1,
                    "false_positive": 0,
                    "false_negative": 0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                },
            }
        }

    def test_should_group_multiple_methods_under_same_field(self):
        doc_scores = [
            self._make_score("title", "exact", tp=1),
            self._make_score("title", "levenshtein", tp=1),
        ]
        result = _doc_scores_to_dict(doc_scores)
        assert set(result["title"].keys()) == {"scoring_type", "exact", "levenshtein"}

    def test_should_include_scoring_type_from_entry(self):
        result = _doc_scores_to_dict(
            [self._make_score("author_full_names", "levenshtein", tp=3, scoring_type="ulist")]
        )
        assert result["author_full_names"]["scoring_type"] == "ulist"

    def test_should_handle_empty_list(self):
        assert not _doc_scores_to_dict([])


class TestRenderReport:
    def test_should_include_header(self):
        result = _render_report({}, [], {}, None)
        assert "## ScienceBeam Parser Evaluation" in result

    def test_should_show_no_results_for_empty_corpus(self):
        result = _render_report({"biorxiv": {"n": 0}}, ["title"], {"title": "string"}, None)
        assert "biorxiv" in result
        assert "_No results._" in result

    def test_should_render_f1_scores_in_table(self):
        aggregated = [
            {
                "scoring_type": "string",
                "scoring_method": "exact",
                "summary_scores": {
                    "by-field": {"title": {"scores": {"f1": 0.85}}}
                },
            }
        ]
        result = _render_report(
            {"biorxiv": {"n": 5, "aggregated": aggregated}},
            ["title"],
            {"title": "string"},
            None,
        )
        assert "0.850" in result
        assert "title" in result

    def test_should_show_type_column(self):
        aggregated = [
            {
                "scoring_type": "ulist",
                "scoring_method": "levenshtein",
                "summary_scores": {
                    "by-field": {"author_full_names": {"scores": {"f1": 0.75}}}
                },
            }
        ]
        result = _render_report(
            {"biorxiv": {"n": 5, "aggregated": aggregated}},
            ["author_full_names"],
            {"author_full_names": "ulist"},
            None,
        )
        assert "Type" in result
        assert "ulist" in result

    def test_should_show_precision_and_recall_behind_each_f1(self):
        aggregated = [
            {
                "scoring_type": "partial_ulist",
                "scoring_method": "edit_sim",
                "summary_scores": {
                    "by-field": {
                        "affiliation_text": {
                            "scores": {"f1": 0.47, "precision": 0.31, "recall": 0.99}
                        }
                    }
                },
            }
        ]
        result = _render_report(
            {"ore": {"n": 5, "aggregated": aggregated}},
            ["affiliation_text"],
            {"affiliation_text": "partial_ulist"},
            None,
        )
        assert "edit_sim P / R" in result
        assert "0.310 / 0.990" in result

    def test_should_keep_precision_and_recall_out_of_a_budgeted_comment(self):
        aggregated = [
            {
                "scoring_type": "partial_ulist",
                "scoring_method": "edit_sim",
                "summary_scores": {
                    "by-field": {
                        "affiliation_text": {
                            "scores": {"f1": 0.47, "precision": 0.31, "recall": 0.99}
                        }
                    }
                },
            }
        ]
        result = _render_report(
            {"ore": {"n": 5, "aggregated": aggregated}},
            ["affiliation_text"],
            {"affiliation_text": "partial_ulist"},
            None,
            budget=COMMENT_BUDGET,
        )
        assert "0.470" in result
        assert "P / R" not in result

    def test_should_deduplicate_method_columns_across_scoring_types(self):
        aggregated = [
            {
                "scoring_type": "string",
                "scoring_method": "levenshtein",
                "summary_scores": {"by-field": {"title": {"scores": {"f1": 0.9}}}},
            },
            {
                "scoring_type": "ulist",
                "scoring_method": "levenshtein",
                "summary_scores": {
                    "by-field": {"author_full_names": {"scores": {"f1": 0.75}}}
                },
            },
        ]
        result = _render_report(
            {"biorxiv": {"n": 5, "aggregated": aggregated}},
            ["title", "author_full_names"],
            {"title": "string", "author_full_names": "ulist"},
            None,
        )
        assert result.count("levenshtein F1") == 1

    def test_should_show_dash_for_method_not_configured_for_field_type(self):
        aggregated = [
            {
                "scoring_type": "string",
                "scoring_method": "exact",
                "summary_scores": {"by-field": {}},
            }
        ]
        result = _render_report(
            {"biorxiv": {"n": 5, "aggregated": aggregated}},
            ["author_full_names"],
            {"author_full_names": "ulist"},
            None,
        )
        assert "— |" in result

    def test_should_include_run_provenance_when_provided(self):
        run_record = {"parser_image": "my-image:v1", "parser_config": "default", "mode": "smoke"}
        result = _render_report({}, [], {}, run_record)
        assert "my-image:v1" in result
        assert "default" in result


class TestRunScoreSplitDetermination:
    _CONFIG = {
        "dataset": {
            "splits": {
                "train": {"train_corpus": {}},
                "validation": {"validation_corpus": {}},
            }
        },
        "fields": ["title"],
        "scoring": {
            "default_methods": ["levenshtein"],
            "default_type": "string",
            "per_field": {},
        },
    }

    def _scored_corpora(self, mock_score_corpus) -> list:
        return [call.args[0] for call in mock_score_corpus.call_args_list]

    def test_split_override_takes_precedence_over_run_json(self, tmp_path: Path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "run.json").write_text(json.dumps({"split": "train"}))

        with patch("benchmarks.score.prepare_judge"), \
             patch("benchmarks.score._score_corpus", return_value={"n": 0}) as mock_score:
            run_score(
                config=self._CONFIG,
                run_dir=run_dir,
                data_dir=tmp_path / "data",
                out_path=tmp_path / "report.md",
                split_override="validation",
            )

        assert self._scored_corpora(mock_score) == ["validation_corpus"]

    def test_uses_split_from_run_json_when_no_override(self, tmp_path: Path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "run.json").write_text(json.dumps({"split": "validation"}))

        with patch("benchmarks.score.prepare_judge"), \
             patch("benchmarks.score._score_corpus", return_value={"n": 0}) as mock_score:
            run_score(
                config=self._CONFIG,
                run_dir=run_dir,
                data_dir=tmp_path / "data",
                out_path=tmp_path / "report.md",
                split_override=None,
            )

        assert self._scored_corpora(mock_score) == ["validation_corpus"]

    def test_defaults_to_train_when_no_override_and_no_run_json(self, tmp_path: Path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()

        with patch("benchmarks.score.prepare_judge"), \
             patch("benchmarks.score._score_corpus", return_value={"n": 0}) as mock_score:
            run_score(
                config=self._CONFIG,
                run_dir=run_dir,
                data_dir=tmp_path / "data",
                out_path=tmp_path / "report.md",
                split_override=None,
            )

        assert self._scored_corpora(mock_score) == ["train_corpus"]


class TestRunScoreCorpusSelection:
    """Which corpora get scored once one of them is opt-in.

    The gap these cover is a run whose predictions all came from the store: no
    run.json is written then, so nothing but the caller's opt-in set says the
    corpus was covered, and an unscored corpus vanishes from summary.json and
    from the comparison built out of it without a warning.
    """

    _CONFIG = {
        "dataset": {
            "repo_id": "org/repo",
            "revision": "main",
            "splits": {
                "validation": {
                    "ore": {"file": "ore/val.parquet"},
                    "plos": {
                        "repo_id": "private/plos",
                        "revision": "corpus-v001",
                        "path": "validation/",
                        "manifest": "splits/corpus-v001.csv",
                        "stratum": "journal",
                        "optional": True,
                    },
                }
            },
        },
        "fields": ["title"],
        "scoring": {"default_methods": ["levenshtein"], "default_type": "string",
                    "per_field": {}},
    }

    def _score(
        self, tmp_path: Path, run_json: Optional[dict] = None, include=None
    ) -> list:
        run_dir = tmp_path / "run"
        run_dir.mkdir(exist_ok=True)
        if run_json is not None:
            (run_dir / "run.json").write_text(json.dumps(run_json))
        with patch("benchmarks.score.prepare_judge"), \
             patch("benchmarks.score._score_corpus", return_value={"n": 0}) as mock_score:
            run_score(
                config=self._CONFIG,
                run_dir=run_dir,
                data_dir=tmp_path / "data",
                out_path=tmp_path / "report.md",
                split_override="validation",
                include=include,
            )
        return [call.args[0] for call in mock_score.call_args_list]

    def test_leaves_out_an_opt_in_corpus_nobody_asked_for(self, tmp_path: Path):
        assert self._score(tmp_path) == ["ore"]

    def test_scores_an_opt_in_corpus_the_caller_asked_for(self, tmp_path: Path):
        assert self._score(tmp_path, include=["plos"]) == ["ore", "plos"]

    def test_run_json_is_the_authority_where_it_exists(self, tmp_path: Path):
        scored = self._score(
            tmp_path, run_json={"split": "validation", "corpora": ["ore", "plos"]}
        )
        assert scored == ["ore", "plos"]


class TestRunScoreLlmUsage:
    _CONFIG = {
        "dataset": {"splits": {"train": {"biorxiv": {}}}},
        "fields": ["title"],
        "scoring": {
            "default_methods": ["levenshtein"],
            "default_type": "string",
            "per_field": {},
        },
    }

    def _run(self, tmp_path: Path, manifest_entries: list) -> dict:
        run_dir = tmp_path / "run"
        manifest = run_dir / "predictions" / "manifest.jsonl"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(
            "".join(json.dumps(entry) + "\n" for entry in manifest_entries)
        )
        with patch("benchmarks.score.prepare_judge"), \
             patch("benchmarks.score._score_corpus", return_value={"n": 1}):
            run_score(
                config=self._CONFIG,
                run_dir=run_dir,
                data_dir=tmp_path / "data",
                out_path=tmp_path / "report.md",
                split_override="train",
            )
        return json.loads((run_dir / "summary.json").read_text())

    def test_should_aggregate_usage_from_the_manifest(self, tmp_path: Path):
        summary = self._run(tmp_path, [
            {
                "corpus": "biorxiv", "record_id": "doc1", "status": "ok",
                "llm_usage": {"calls": 2, "input_tokens": 200, "output_tokens": 100},
            },
            {
                "corpus": "biorxiv", "record_id": "doc2", "status": "error",
                "llm_usage": {"calls": 1, "input_tokens": 100, "output_tokens": 16000},
            },
        ])
        usage = summary["llm_usage"]["biorxiv"]
        assert usage["calls"] == 3
        assert usage["output_tokens"] == 16100
        assert usage["n_attempted"] == 2
        assert usage["n_with_usage"] == 2

    def test_should_leave_the_summary_unchanged_without_usage(self, tmp_path: Path):
        summary = self._run(tmp_path, [
            {"corpus": "biorxiv", "record_id": "doc1", "status": "ok"},
        ])
        assert "llm_usage" not in summary

    def test_should_aggregate_latency_from_the_manifest(self, tmp_path: Path):
        summary = self._run(tmp_path, [
            {
                "corpus": "biorxiv", "record_id": f"doc{index}", "status": "ok",
                "elapsed_ms": elapsed_ms,
            }
            for index, elapsed_ms in enumerate([1000, 2000, 3000, 4000, 60000])
        ])
        assert summary["cost"]["latency_ms"] == {"n": 5, "median": 3000, "p90": 60000}

    def test_should_aggregate_what_every_run_in_the_manifest_cost(self, tmp_path: Path):
        summary = self._run(tmp_path, [
            {
                "corpus": "biorxiv", "record_id": "doc1", "status": "ok",
                "elapsed_ms": 1000,
            },
            {
                "type": "run", "started_at": "2026-10-05T10:00:00.1+00:00",
                "concurrency": 4, "n_processed": 40, "n_predicted": 40, "elapsed_s": 400.0,
                "machine": {"cpu_model": "AMD EPYC 7763", "cpu_count": 4,
                            "cpu_seconds": 1200.0},
            },
            {
                "type": "run", "started_at": "2026-10-06T10:00:00.1+00:00",
                "concurrency": 4, "n_processed": 20, "n_predicted": 20, "elapsed_s": 200.0,
                "machine": {"cpu_model": "AMD EPYC 7763", "cpu_count": 4,
                            "cpu_seconds": 600.0},
            },
        ])
        assert summary["cost"]["n_runs"] == 2
        assert summary["cost"]["n_predicted"] == 60
        assert summary["cost"]["cpu_seconds"] == 1800.0

    def test_should_leave_the_summary_unchanged_without_a_prediction(self, tmp_path: Path):
        summary = self._run(tmp_path, [
            {
                "corpus": "biorxiv", "record_id": "doc1", "status": "error",
                "elapsed_ms": 60000,
            },
        ])
        assert "cost" not in summary


GOLD_JATS_1 = b"""<article>
  <front>
    <article-meta>
      <title-group><article-title>The title</article-title></title-group>
      <contrib-group>
        <contrib contrib-type="person">
          <name><surname>Smith</surname><given-names>Jo</given-names></name>
        </contrib>
      </contrib-group>
      <aff>Institute 1</aff>
      <abstract><p>The abstract</p></abstract>
      <kwd-group><kwd>keyword 1</kwd></kwd-group>
    </article-meta>
  </front>
  <body><sec><title>Introduction</title><p>Body text</p></sec></body>
  <back>
    <ack><p>Thanks</p></ack>
    <ref-list><ref><element-citation>
      <article-title>Reference title</article-title>
      <pub-id pub-id-type="doi">10.1234/doi1</pub-id>
    </element-citation></ref></ref-list>
  </back>
</article>"""

PREDICTED_TEI_1 = """<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt><title level="a" type="main">The title</title></titleStmt>
      <sourceDesc><biblStruct><analytic>
        <author>
          <persName><forename type="first">Jo</forename><surname>Smith</surname></persName>
          <affiliation key="aff0">
            <note type="raw_affiliation">Institute 1</note>
            <orgName type="institution">Institute 1</orgName>
          </affiliation>
        </author>
      </analytic></biblStruct></sourceDesc>
    </fileDesc>
    {encoding_desc}
    <profileDesc>
      <abstract><p>The abstract</p></abstract>
      <textClass><keywords><term>keyword 1</term></keywords></textClass>
    </profileDesc>
  </teiHeader>
  <text>
    <body><div><head>Introduction</head><p>Body text</p></div></body>
    <back>
      <div type="acknowledgement"><div><p>Thanks</p></div></div>
      <div type="references"><listBibl><biblStruct>
        <note type="raw_reference">Reference title</note>
        <analytic>
          <title level="a">Reference title</title>
          <idno type="DOI">10.1234/doi1</idno>
        </analytic>
      </biblStruct></listBibl></div>
    </back>
  </text>
</TEI>"""

ENCODING_DESC_1 = """<encodingDesc>
      <appInfo>
        <application ident="sciencebeam-parser" version="1.2.3">
          <label type="profile">profile1</label>
          <label type="profile-digest">digest1</label>
        </application>
      </appInfo>
    </encodingDesc>"""


class TestAttributionIsNotScored:
    """The attribution element must sit where no scored field's xpath looks."""

    def test_should_score_a_prediction_the_same_with_and_without_attribution(self):
        xml_mapping = prepare_judge()
        field_names = [
            "title", "abstract", "author_full_names", "affiliation_text", "keywords",
            "body_section_titles", "acknowledgement", "first_reference_text",
            "reference_title", "reference_doi",
        ]
        measures = ["exact", "levenshtein", "edit_sim"]
        without = _score_pair(
            GOLD_JATS_1,
            PREDICTED_TEI_1.format(encoding_desc="").encode("utf-8"),
            field_names, measures, xml_mapping,
        )
        with_attribution = _score_pair(
            GOLD_JATS_1,
            PREDICTED_TEI_1.format(encoding_desc=ENCODING_DESC_1).encode("utf-8"),
            field_names, measures, xml_mapping,
        )
        assert with_attribution == without
        # A prediction the mapping read nothing out of would pass the comparison
        # above without saying anything about where the element sits.
        assert {score["field_name"] for score in without} == set(field_names)
        assert all(
            score["match_score"]["actual_something"]
            for score in without
            if score["scoring_method"] == "exact"
        )


class TestTheDeclaredLanguage:
    def _language_score(self, gold: bytes, predicted: bytes) -> dict:
        scores = _score_pair(gold, predicted, ["language"], ["exact"], prepare_judge())
        return scores[0]["match_score"]

    def _predicted_tei(self, text_attributes: str) -> bytes:
        return PREDICTED_TEI_1.format(encoding_desc="").replace(
            "<text>", f"<text{text_attributes}>"
        ).encode("utf-8")

    def test_should_match_the_text_language_with_the_article_language(self):
        match_score = self._language_score(
            GOLD_JATS_1.replace(b"<article>", b'<article xml:lang="pt">'),
            self._predicted_tei(' xml:lang="pt"'),
        )
        assert match_score["true_positive"] == 1

    def test_should_miss_another_language(self):
        match_score = self._language_score(
            GOLD_JATS_1.replace(b"<article>", b'<article xml:lang="pt">'),
            self._predicted_tei(' xml:lang="es"'),
        )
        assert match_score["true_positive"] == 0

    def test_should_read_the_language_of_a_jats_prediction_from_its_article(self):
        match_score = self._language_score(
            GOLD_JATS_1.replace(b"<article>", b'<article xml:lang="pt">'),
            GOLD_JATS_1.replace(b"<article>", b'<article xml:lang="pt">'),
        )
        assert match_score["true_positive"] == 1

    def test_should_expect_nothing_where_the_gold_declares_no_language(self):
        match_score = self._language_score(
            GOLD_JATS_1, self._predicted_tei(' xml:lang="es"')
        )
        assert not match_score["expected_something"]


class TestAnAffiliationScoredAsThePagePrintsIt:
    """A label identifies an affiliation rather than naming it, and a gold that holds
    the printed string as well as the parts it was built from says it twice."""

    def _affiliation_scores(self, gold_aff: str, predicted_raw_affiliation: str) -> dict:
        gold = GOLD_JATS_1.replace(b"<aff>Institute 1</aff>", gold_aff.encode("utf-8"))
        predicted = PREDICTED_TEI_1.format(encoding_desc="").replace(
            '<note type="raw_affiliation">Institute 1</note>',
            predicted_raw_affiliation,
        ).encode("utf-8")
        scores = _score_pair(
            gold, predicted, ["affiliation_text"], ["exact"], prepare_judge(),
            scoring_types_by_field_map={"affiliation_text": ["partial_ulist"]},
        )
        return scores[0]["match_score"]

    def test_should_match_where_only_the_labels_differ(self):
        match_score = self._affiliation_scores(
            "<aff><label>1</label>Institute 1</aff>",
            '<note type="raw_affiliation"><label>2</label>Institute 1</note>',
        )
        assert match_score["true_positive"] == 1

    def test_should_read_the_gold_from_the_printed_string(self):
        match_score = self._affiliation_scores(
            '<aff><institution content-type="original">Institute 1</institution>'
            '<institution content-type="orgname">Institute 1</institution>'
            "<country>Nowhere</country></aff>",
            '<note type="raw_affiliation">Institute 1</note>',
        )
        assert match_score["true_positive"] == 1

    def test_should_read_the_whole_gold_where_there_is_no_printed_string(self):
        match_score = self._affiliation_scores(
            '<aff><institution content-type="orgname">Institute 1</institution></aff>',
            '<note type="raw_affiliation">Institute 1</note>',
        )
        assert match_score["true_positive"] == 1


class TestATitleScoredWithAndWithoutItsCase:
    """A publisher's capitals are not a different title, and are scored apart."""

    def test_should_score_a_title_set_in_capitals_both_ways(self):
        predicted_tei = PREDICTED_TEI_1.format(encoding_desc="").replace(
            '<title level="a" type="main">The title</title>',
            '<title level="a" type="main">THE TITLE</title>',
        ).encode("utf-8")
        scores = _score_pair(
            GOLD_JATS_1, predicted_tei,
            ["title", "title_any_case"], ["exact"], prepare_judge(),
            field_sources={"title_any_case": ("title", "title")},
            lower_case_fields={"title_any_case"},
        )
        by_field = {score["field_name"]: score["match_score"] for score in scores}
        assert by_field["title"]["true_positive"] == 0
        assert by_field["title_any_case"]["true_positive"] == 1

    def test_should_score_a_title_that_differs_in_more_than_case_as_wrong_both_ways(self):
        predicted_tei = PREDICTED_TEI_1.format(encoding_desc="").replace(
            '<title level="a" type="main">The title</title>',
            '<title level="a" type="main">A DIFFERENT TITLE ENTIRELY</title>',
        ).encode("utf-8")
        scores = _score_pair(
            GOLD_JATS_1, predicted_tei,
            ["title", "title_any_case"], ["exact"], prepare_judge(),
            field_sources={"title_any_case": ("title", "title")},
            lower_case_fields={"title_any_case"},
        )
        by_field = {score["field_name"]: score["match_score"] for score in scores}
        assert by_field["title"]["true_positive"] == 0
        assert by_field["title_any_case"]["true_positive"] == 0


class TestATitleInAnotherLanguage:
    """A title the deposit declares as a translation still counts as found."""

    def _scores(self, predicted_title: str):
        predicted_tei = PREDICTED_TEI_1.format(encoding_desc="").replace(
            '<title level="a" type="main">The title</title>',
            f'<title level="a" type="main">{predicted_title}</title>',
        ).encode("utf-8")
        gold = GOLD_JATS_1.replace(
            b"<title-group><article-title>The title</article-title></title-group>",
            b"<title-group><article-title>The title</article-title>"
            b"<trans-title-group><trans-title>El titulo</trans-title></trans-title-group>"
            b"</title-group>",
        )
        scores = _score_pair(
            gold, predicted_tei,
            ["title", "title_any_language"], ["levenshtein"], prepare_judge(),
            field_sources={"title_any_language": ("titles", "titles")},
            scoring_types_by_field_map={"title_any_language": ["best_match"]},
            lower_case_fields={"title_any_language"},
        )
        return {s["field_name"]: s["match_score"] for s in scores}

    def test_should_credit_the_translated_title_the_page_set_first(self):
        by_field = self._scores("EL TITULO")
        assert by_field["title"]["true_positive"] == 0
        assert by_field["title_any_language"]["true_positive"] == 1

    def test_should_not_credit_a_title_the_deposit_does_not_declare(self):
        by_field = self._scores("A WHOLLY DIFFERENT HEADING")
        assert by_field["title"]["true_positive"] == 0
        assert by_field["title_any_language"]["true_positive"] == 0


class TestFurtherAbstractIsNotScored:
    """A prediction carrying more than one abstract is scored on the first."""

    def test_should_score_the_first_abstract_rather_than_the_abstracts_joined(self):
        predicted_tei = PREDICTED_TEI_1.format(encoding_desc="").replace(
            "<abstract><p>The abstract</p></abstract>",
            "<abstract><p>The abstract</p></abstract>"
            "<abstract><p>O resumo</p></abstract>"
        ).encode("utf-8")
        scores = _score_pair(
            GOLD_JATS_1, predicted_tei, ["abstract"], ["exact"], prepare_judge(),
        )
        assert [score["match_score"]["true_positive"] for score in scores] == [1]


# GOLD_JATS_1 with the link its author and affiliation only have by position made explicit.
GOLD_JATS_LINKED_1 = GOLD_JATS_1.replace(
    b"</name>", b'</name><xref ref-type="aff" rid="aff1"/>'
).replace(b"<aff>", b'<aff id="aff1">')


class TestScoreLinkedAffiliationField:
    """`affiliation_linked` has no xpath in the judge's mapping, so it is scored beside
    the fields that do and has to come out of a run looking like one of them."""

    _CONFIG = {
        "fields": ["title", "affiliation_linked"],
        "scoring": {"default_methods": ["levenshtein", "edit_sim"], "default_type": "string"},
    }

    def test_should_score_the_linked_field_beside_the_fields_the_judge_reads(self):
        doc_scores = _score_pair(
            GOLD_JATS_LINKED_1,
            PREDICTED_TEI_1.format(encoding_desc="").encode("utf-8"),
            ["title", "affiliation_linked"], ["levenshtein"], prepare_judge(),
        )
        fields = _doc_scores_to_dict(doc_scores)
        assert set(fields) == {"title", "affiliation_linked"}
        assert fields["title"]["levenshtein"]["true_positive"] == 1
        assert fields["affiliation_linked"]["scoring_type"] == "linked"
        assert fields["affiliation_linked"]["levenshtein"]["true_positive"] == 1
        assert fields["affiliation_linked"]["levenshtein"]["f1"] == 1.0

    def test_should_report_the_linked_field_over_the_documents_with_an_explicit_link(
        self, tmp_path: Path
    ):
        run_dir = tmp_path / "run"
        gold_dir = tmp_path / "data" / "train" / "biorxiv"
        pred_dir = run_dir / "predictions" / "biorxiv"
        gold_dir.mkdir(parents=True)
        pred_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps(
            {"split": "train", "corpora": ["biorxiv"]}
        ))
        for record_id, gold_xml in (("linked", GOLD_JATS_LINKED_1), ("positional", GOLD_JATS_1)):
            (gold_dir / f"{record_id}.jats.xml").write_bytes(gold_xml)
            (pred_dir / f"{record_id}.tei.xml").write_text(
                PREDICTED_TEI_1.format(encoding_desc=""), encoding="utf-8"
            )

        run_score(
            config=self._CONFIG, run_dir=run_dir, data_dir=tmp_path / "data", out_path=None,
        )

        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["field_scoring_types"]["affiliation_linked"] == "linked"
        corpus = summary["corpora"]["biorxiv"]
        assert corpus["gold_presence"]["affiliation_linked"] == {
            "n": 2, "n_gold": 1, "no_gold_docs": 0, "no_gold_values": 0,
        }
        for method in ("levenshtein", "edit_sim"):
            assert _f1_from_aggregated(
                corpus["aggregated"], "affiliation_linked", "linked", method
            ) == 1.0
        report = (run_dir / "report.md").read_text()
        assert "| affiliation_linked | linked | 2 | 1.000 | 1.000 |" in report


class TestScoreCitationLinkCountsField:
    def test_should_score_the_citation_field_beside_the_fields_the_judge_reads(self):
        gold = (
            b'<article><body><p>As shown <xref ref-type="bibr" rid="r1">1</xref>.</p></body>'
            b'<back><ref-list><ref id="r1"><mixed-citation>Quill A. Lantern beetles. 2011.'
            b'</mixed-citation></ref></ref-list></back></article>'
        )
        predicted = (
            b'<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><p>As shown '
            b'<ref type="bibr" target="#b0">1</ref>.</p></body><back><div><listBibl>'
            b'<biblStruct xml:id="b0"><note type="raw_reference">Quill A. Lantern beetles. 2011.'
            b'</note></biblStruct></listBibl></div></back></text></TEI>'
        )
        fields = _doc_scores_to_dict(_score_pair(
            gold, predicted, ["citation_link_counts"], ["exact"], prepare_judge(),
        ))
        assert fields["citation_link_counts"]["scoring_type"] == "linked"
        assert fields["citation_link_counts"]["exact"]["f1"] == 1.0


class TestCoverageNote:
    def _report(self, run_record: dict) -> str:
        return _render_report({}, [], {}, run_record)

    def test_should_say_how_many_documents_a_retry_recovered(self):
        result = self._report({"n_recovered": 3, "n_errors": 0, "retry_passes": 2})
        assert "**Coverage:** 3 recovered on retry" in result

    def test_should_say_how_many_documents_were_never_predicted(self):
        result = self._report({"n_recovered": 0, "n_errors": 2, "retry_passes": 1})
        assert "2 without a prediction, and so not scored" in result

    def test_should_state_both_when_a_run_recovered_some_and_lost_others(self):
        result = self._report({"n_recovered": 3, "n_errors": 1, "retry_passes": 2})
        assert "3 recovered on retry, 1 without a prediction" in result

    def test_should_stay_silent_when_every_document_was_predicted_first_time(self):
        result = self._report({"n_recovered": 0, "n_errors": 0, "retry_passes": 2})
        assert "Coverage" not in result

    def test_should_stay_silent_for_a_run_record_that_predates_the_counts(self):
        assert "Coverage" not in self._report({"mode": "smoke"})


def _aggregated(method: str, field: str, f1: float, scoring_type: str = "string") -> list:
    return [{
        "scoring_type": scoring_type,
        "scoring_method": method,
        "summary_scores": {"by-field": {field: {"scores": {"f1": f1}}}},
    }]


def _gold_presence(n: int, n_gold: int, no_gold_docs: int = 0, no_gold_values: int = 0) -> dict:
    return {
        "n": n, "n_gold": n_gold,
        "no_gold_docs": no_gold_docs, "no_gold_values": no_gold_values,
    }


class TestRenderReportGoldSplit:
    def test_should_dash_a_field_the_corpus_records_no_gold_for(self):
        result = _render_report(
            {"pkp": {
                "n": 40,
                "aggregated": _aggregated("edit_sim", "acknowledgement", 0.0),
                "gold_presence": {"acknowledgement": _gold_presence(40, 0, 14, 14)},
            }},
            ["acknowledgement"], {"acknowledgement": "string"}, None,
        )
        assert "| acknowledgement | string | 40 | — |" in result
        assert "0.000" not in result

    def test_should_pair_a_row_over_the_documents_whose_gold_records_the_field(self):
        result = _render_report(
            {"scielo_br": {
                "n": 40,
                "aggregated": _aggregated("edit_sim", "acknowledgement", 0.429),
                "aggregated_gold_present": _aggregated("edit_sim", "acknowledgement", 0.590),
                "gold_presence": {"acknowledgement": _gold_presence(40, 5, 3, 3)},
            }},
            ["acknowledgement"], {"acknowledgement": "string"}, None,
        )
        assert "| acknowledgement | string | all 40 | 0.429 |" in result
        assert "| acknowledgement | string | gold 5 | 0.590 |" in result

    def test_should_not_pair_a_row_over_no_documents(self):
        result = _render_report(
            {"pkp": {
                "n": 40,
                "aggregated": _aggregated("edit_sim", "reference_title", 0.0, "partial_list"),
                "gold_presence": {"reference_title": _gold_presence(40, 0, 37, 650)},
            }},
            ["reference_title"], {"reference_title": "partial_list"}, None,
        )
        assert "gold 0" not in result
        assert "| reference_title | partial_list | 40 | — |" in result

    def test_should_count_what_was_produced_where_the_gold_records_nothing(self):
        result = _render_report(
            {"pkp": {
                "n": 40,
                "aggregated": _aggregated("edit_sim", "reference_title", 0.0, "partial_list"),
                "gold_presence": {"reference_title": _gold_presence(40, 0, 37, 650)},
            }},
            ["reference_title"], {"reference_title": "partial_list"}, None,
        )
        counts = result.split("Produced where the gold records nothing:")[1]
        assert "| reference_title | 40 | 37 docs, 650 values |" in counts

    def test_should_state_that_a_model_produced_nothing(self):
        result = _render_report(
            {"pkp": {
                "n": 40,
                "aggregated": _aggregated("edit_sim", "keywords", 0.0, "partial_ulist"),
                "gold_presence": {"keywords": _gold_presence(40, 0)},
            }},
            ["keywords"], {"keywords": "partial_ulist"}, None,
        )
        assert "| keywords | 40 | none |" in result

    def test_should_omit_the_section_where_the_gold_records_every_document(self):
        result = _render_report(
            {"biorxiv": {
                "n": 31,
                "aggregated": _aggregated("edit_sim", "title", 0.9),
                "aggregated_gold_present": _aggregated("edit_sim", "title", 0.9),
                "gold_presence": {"title": _gold_presence(31, 31)},
            }},
            ["title"], {"title": "string"}, None,
        )
        assert "Produced where the gold records nothing" not in result
        assert "| title | string | 31 | 0.900 |" in result

    def test_should_omit_the_section_for_a_run_scored_before_the_split(self):
        result = _render_report(
            {"biorxiv": {"n": 31, "aggregated": _aggregated("edit_sim", "title", 0.9)}},
            ["title"], {"title": "string"}, None,
        )
        assert "Produced where the gold records nothing" not in result
        assert "0.900" in result


def _scored_document(field: str, expected: int, predicted: int, sim: float = 0.0) -> dict:
    return {
        field: {
            "scoring_type": "string",
            "edit_sim": {
                "sim_sum": sim, "expected_count": expected, "predicted_count": predicted,
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
            },
        }
    }


class TestDocScoresFromDict:
    def test_should_round_trip_doc_scores_to_dict(self):
        doc_scores = [{
            "field_name": "title",
            "scoring_type": "string",
            "scoring_method": "edit_sim",
            "match_score": {"sim_sum": 0.5, "expected_count": 1, "predicted_count": 1},
        }]
        result = list(_doc_scores_from_dict(_doc_scores_to_dict(doc_scores)))
        assert len(result) == 1
        assert result[0]["field_name"] == "title"
        assert result[0]["scoring_type"] == "string"
        assert result[0]["scoring_method"] == "edit_sim"
        # `_doc_scores_to_dict` also stores precision/recall/f1; the counts are what the
        # sums read.
        assert result[0]["match_score"]["sim_sum"] == 0.5
        assert result[0]["match_score"]["expected_count"] == 1


class TestSummariseDocuments:
    def test_should_report_no_aggregate_for_no_documents(self):
        assert _summarise_documents([], ["title"], {"title": ["edit_sim"]}) == {"n": 0}

    def test_should_aggregate_over_every_document_and_over_the_gold_present_ones(self):
        documents = [
            _scored_document("acknowledgement", expected=1, predicted=1, sim=1.0),
            _scored_document("acknowledgement", expected=0, predicted=1),
        ]
        result = _summarise_documents(
            documents, ["acknowledgement"], {"acknowledgement": ["edit_sim"]}
        )
        assert result["n"] == 2
        assert result["gold_presence"]["acknowledgement"] == {
            "n": 2, "n_gold": 1, "no_gold_docs": 1, "no_gold_values": 1,
        }
        combined = _f1_from_aggregated(
            result["aggregated"], "acknowledgement", "string", "edit_sim"
        )
        conditional = _f1_from_aggregated(
            result["aggregated_gold_present"], "acknowledgement", "string", "edit_sim"
        )
        # The spurious prediction only enlarges precision's denominator.
        assert combined == pytest.approx(2 / 3)
        assert conditional == pytest.approx(1.0)

    def test_should_ignore_a_method_the_config_no_longer_asks_for(self):
        documents = [_scored_document("title", expected=1, predicted=1, sim=1.0)]
        result = _summarise_documents(documents, ["title"], {"title": ["levenshtein"]})
        assert result == {"n": 1}


class TestRunScoreFromScores:
    def test_should_summarise_existing_score_files_without_scoring_again(self, tmp_path):
        run_dir = tmp_path / "run"
        scores_dir = run_dir / "scores" / "biorxiv"
        scores_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps(
            {"split": "train", "corpora": ["biorxiv"]}
        ))
        for record_id, expected in (("a", 1), ("b", 0)):
            (scores_dir / f"{record_id}.json").write_text(json.dumps({
                "record_id": record_id, "corpus": "biorxiv",
                "fields": _scored_document("acknowledgement", expected, 1, sim=1.0),
            }))

        with patch("benchmarks.score._score_corpus") as score_corpus:
            run_score(
                config={
                    "fields": ["acknowledgement"],
                    "scoring": {"default_methods": ["edit_sim"], "default_type": "string"},
                },
                run_dir=run_dir, data_dir=tmp_path / "data", out_path=None,
                from_scores=True,
            )
        score_corpus.assert_not_called()

        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["corpora"]["biorxiv"]["n"] == 2
        assert summary["corpora"]["biorxiv"]["gold_presence"]["acknowledgement"] == {
            "n": 2, "n_gold": 1, "no_gold_docs": 1, "no_gold_values": 1,
        }

    def test_should_warn_and_report_nothing_where_a_corpus_was_never_scored(
        self, tmp_path, caplog
    ):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "run.json").write_text(json.dumps(
            {"split": "train", "corpora": ["biorxiv"]}
        ))
        run_score(
            config={"fields": ["title"], "scoring": {}},
            run_dir=run_dir, data_dir=tmp_path / "data", out_path=None,
            from_scores=True,
        )
        assert "No scores directory" in caplog.text
        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["corpora"]["biorxiv"] == {"n": 0}


MULTILINGUAL_GOLD_JATS = b"""<article>
  <front>
    <article-meta>
      <abstract><p>O resumo do artigo, tal como o editor o registou.</p></abstract>
      <trans-abstract xml:lang="en">
        <p>The abstract of the article, as the publisher recorded it.</p>
      </trans-abstract>
    </article-meta>
  </front>
</article>"""

TRANSLATED_ABSTRACT_TEI = b"""<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader><profileDesc><abstract>
    <div><p>The abstract of the article, as the publisher recorded it.</p></div>
  </abstract></profileDesc></teiHeader>
</TEI>"""


class TestScoringAMultilingualAbstract:
    def _score(self, gold: bytes, predicted: bytes) -> dict:
        scores = _score_pair(
            gold, predicted, ["abstract_any_language"], ["edit_sim"], prepare_judge(),
            scoring_types_by_field_map={"abstract_any_language": ["best_match"]},
        )
        return scores[0]["match_score"]

    def test_should_credit_a_prediction_matching_the_translation(self):
        match_score = self._score(MULTILINGUAL_GOLD_JATS, TRANSLATED_ABSTRACT_TEI)
        assert match_score["sim_sum"] == 1.0

    def test_should_record_that_the_credited_value_was_not_the_article_own(self):
        match_score = self._score(MULTILINGUAL_GOLD_JATS, TRANSLATED_ABSTRACT_TEI)
        assert match_score["matched_expected_index"] == 1
        assert match_score["n_expected_values"] == 2

    def test_should_not_score_the_prediction_against_the_languages_joined(self):
        glued = _score_pair(
            MULTILINGUAL_GOLD_JATS, TRANSLATED_ABSTRACT_TEI,
            ["abstract_any_language"], ["edit_sim"], prepare_judge(),
            scoring_types_by_field_map={"abstract_any_language": ["string"]},
        )
        assert glued[0]["match_score"]["sim_sum"] < 1.0

    def test_should_score_the_article_own_abstract_as_a_single_value(self):
        scores = _score_pair(
            MULTILINGUAL_GOLD_JATS, TRANSLATED_ABSTRACT_TEI,
            ["abstract"], ["edit_sim"], prepare_judge(),
            scoring_types_by_field_map={"abstract": ["string"]},
        )
        assert scores[0]["match_score"]["sim_sum"] < 0.5


MULTILINGUAL_PREDICTED_JATS = b"""<article>
  <front>
    <article-meta>
      <abstract><p>The abstract of the article, as the publisher recorded it.</p></abstract>
      <trans-abstract xml:lang="pt">
        <p>O resumo do artigo, tal como o editor o registou.</p>
      </trans-abstract>
    </article-meta>
  </front>
</article>"""

TRANSLATION_ONLY_PREDICTED_JATS = b"""<article>
  <front>
    <article-meta>
      <abstract><p>The abstract of the article, as the publisher recorded it.</p></abstract>
    </article-meta>
  </front>
</article>"""


class TestScoringAJatsPredictionCarryingVariants:
    """What the shipped configuration does with a prediction that files the article's own
    abstract as the translation, which is what a JATS-producing tool can do and TEI cannot.
    """

    def _scores(self, predicted: bytes) -> dict:
        with open("benchmarks/eval.yml", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        per_field = config["scoring"]["per_field"]
        fields = [f for f in config["fields"] if f.startswith("abstract")]
        doc_scores = _score_pair(
            MULTILINGUAL_GOLD_JATS, predicted, fields, ["edit_sim"], prepare_judge(),
            scoring_types_by_field_map={
                f: [per_field.get(f, {}).get("type", "string")] for f in fields
            },
            field_sources=_build_field_sources(fields, per_field),
        )
        return {
            score["field_name"]: score["match_score"]["sim_sum"] for score in doc_scores
        }

    def test_should_credit_the_article_own_abstract_filed_as_the_translation(self):
        scores = self._scores(MULTILINGUAL_PREDICTED_JATS)
        assert scores["abstract_anywhere"] == 1.0
        assert scores["abstract_any_language"] == 1.0

    def test_should_not_credit_it_where_the_field_names_the_element(self):
        scores = self._scores(MULTILINGUAL_PREDICTED_JATS)
        assert scores["abstract"] < 0.5

    def test_should_credit_only_the_lenient_field_where_the_translation_is_all_it_found(self):
        scores = self._scores(TRANSLATION_ONLY_PREDICTED_JATS)
        assert scores["abstract"] < 0.5
        assert scores["abstract_anywhere"] < 0.5
        assert scores["abstract_any_language"] == 1.0


REFERENCE_ONE = "Quill A. Tidal rhythms in imaginary estuaries. J Invented Sci. 2001;3:1-9."
REFERENCE_TWO = (
    "Harrow B, Lantern C. Foraging by moonlight in an invented marsh. Fict Ecol. 2004;7:10-19."
)
REFERENCE_THREE = (
    "Mossgrove D. A field guide to unreal wading birds. Nowhere: Imaginary Press; 2010."
)

REFERENCE_LIST_GOLD_JATS = f"""<article><back><ref-list>
<ref><label>1</label><mixed-citation>{REFERENCE_ONE}</mixed-citation>
<element-citation><person-group><name><surname>Quill</surname></name></person-group>
<article-title>Tidal rhythms in imaginary estuaries</article-title></element-citation></ref>
<ref><label>2</label><mixed-citation>{REFERENCE_TWO}</mixed-citation></ref>
<ref><label>3</label><mixed-citation>{REFERENCE_THREE}</mixed-citation></ref>
</ref-list></back></article>""".encode()


def _tei_references(*raw_references: str) -> bytes:
    bibl = "".join(
        f'<biblStruct><note type="raw_reference">{raw}</note></biblStruct>'
        for raw in raw_references
    )
    return (
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><back><div><listBibl>'
        f"{bibl}</listBibl></div></back></text></TEI>"
    ).encode()


class TestScoringTheDivisionOfTheReferenceList:
    """What the shipped configuration makes of a reference list cut into the wrong
    references."""

    def _scores(self, predicted: bytes) -> dict:
        with open("benchmarks/eval.yml", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        per_field = config["scoring"]["per_field"]
        fields = ["reference_count", "reference_count_exact", "reference_text"]
        doc_scores = _score_pair(
            REFERENCE_LIST_GOLD_JATS, predicted, fields, ["exact", "levenshtein"],
            prepare_judge(),
            scoring_types_by_field_map={f: [per_field[f]["type"]] for f in fields},
            field_sources=_build_field_sources(fields, per_field),
        )
        return {
            (score["field_name"], score["scoring_method"]): (
                score["match_score"]["true_positive"],
                score["match_score"]["false_positive"],
                score["match_score"]["false_negative"],
            )
            for score in doc_scores
        }

    def test_should_match_a_reference_given_twice_in_the_gold_and_in_another_order(self):
        scores = self._scores(_tei_references(REFERENCE_THREE, REFERENCE_TWO, REFERENCE_ONE))
        assert scores[("reference_text", "levenshtein")] == (3, 0, 0)
        assert scores[("reference_count", "exact")] == (3, 0, 0)
        assert scores[("reference_count_exact", "exact")] == (1, 0, 0)

    def test_should_count_two_references_run_together_as_one_missed(self):
        scores = self._scores(
            _tei_references(REFERENCE_ONE, f"{REFERENCE_TWO} {REFERENCE_THREE}")
        )
        assert scores[("reference_count", "exact")] == (2, 0, 1)
        assert scores[("reference_count_exact", "exact")] == (0, 1, 1)
        assert scores[("reference_text", "levenshtein")] == (1, 1, 1)


PAGED_GOLD_JATS = f"""<article><back><ref-list>
<ref><label>1</label><mixed-citation>Quill A. Tidal rhythms in imaginary estuaries.
J Invented Sci. <year>2001</year>;<volume>3</volume>(<issue>2</issue>):
<fpage>1</fpage>-<lpage>9</lpage>. PMID: <pub-id pub-id-type="pmid">12345678</pub-id>
</mixed-citation></ref>
<ref><label>2</label><mixed-citation>{REFERENCE_THREE}</mixed-citation></ref>
<ref><label>3</label><mixed-citation>Harrow B, Lantern C. Foraging by moonlight in an invented
marsh. Fict Ecol. <year>2004</year>;<volume>7</volume>:<fpage>10</fpage>-<lpage>19</lpage>.
</mixed-citation></ref>
</ref-list></back></article>""".encode()


def _tei_paged_reference(raw: str, year: str, volume: str, pages: Tuple[str, str]) -> str:
    return (
        f'<biblStruct><monogr><imprint><date type="published" when="{year}"/>'
        f'<biblScope unit="volume">{volume}</biblScope>'
        f'<biblScope unit="page" from="{pages[0]}" to="{pages[1]}"/></imprint></monogr>'
        f'<note type="raw_reference">{raw}</note></biblStruct>'
    )


class TestScoringAReferencesFieldsThroughItsReference:
    """What the shipped configuration makes of a reference's pages, volume, issue and year
    in a list cut differently from the gold's."""

    FIELDS = [
        "reference_fpage", "reference_lpage", "reference_volume", "reference_issue",
        "reference_year", "reference_pmid",
    ]

    def _scores(self, predicted: bytes) -> dict:
        with open("benchmarks/eval.yml", encoding="utf-8") as config_file:
            per_field = yaml.safe_load(config_file)["scoring"]["per_field"]
        doc_scores = _score_pair(
            PAGED_GOLD_JATS, predicted, self.FIELDS, ["exact"], prepare_judge(),
            scoring_types_by_field_map={f: [per_field[f]["type"]] for f in self.FIELDS},
            field_pair_by=_build_field_pair_by(self.FIELDS, per_field),
        )
        return {
            score["field_name"]: (
                score["match_score"]["true_positive"],
                score["match_score"]["false_positive"],
                score["match_score"]["false_negative"],
            )
            for score in doc_scores
        }

    def test_should_score_each_reference_against_its_own_in_another_order(self):
        predicted = (
            '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><back><div><listBibl>'
            + _tei_paged_reference(REFERENCE_TWO, "2004", "7", ("10", "19"))
            + _tei_paged_reference(REFERENCE_ONE, "2001", "3", ("1", "9"))
            + "</listBibl></div></back></text></TEI>"
        ).encode()
        scores = self._scores(predicted)
        assert scores["reference_fpage"] == (2, 0, 0)
        assert scores["reference_lpage"] == (2, 0, 0)
        assert scores["reference_volume"] == (2, 0, 0)
        assert scores["reference_year"] == (2, 0, 0)
        assert scores["reference_issue"] == (0, 0, 1)

    def test_should_score_a_pmid_only_where_the_gold_gives_one(self):
        reference_one = _tei_paged_reference(REFERENCE_ONE, "2001", "3", ("1", "9"))
        reference_two = _tei_paged_reference(REFERENCE_TWO, "2004", "7", ("10", "19"))
        without_pmid = (
            '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><back><div><listBibl>'
            + reference_one + reference_two
            + "</listBibl></div></back></text></TEI>"
        ).encode()
        with_pmid = without_pmid.replace(
            b'<biblStruct><monogr>', b'<biblStruct><analytic><idno type="PMID">12345678</idno>'
            b'</analytic><monogr>', 1
        )
        assert self._scores(without_pmid)["reference_pmid"] == (0, 0, 1)
        assert self._scores(with_pmid)["reference_pmid"] == (1, 0, 0)

    def test_should_count_a_missed_reference_once_rather_than_shift_those_after_it(self):
        predicted = (
            '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><back><div><listBibl>'
            + _tei_paged_reference(REFERENCE_TWO, "2004", "7", ("10", "19"))
            + "</listBibl></div></back></text></TEI>"
        ).encode()
        assert self._scores(predicted)["reference_fpage"] == (1, 0, 1)


class TestSingleVariantReportBudget:
    CORPORA = [f"corpus_{i}" for i in range(8)]

    def _results(self):
        aggregated = [{
            "scoring_type": "string",
            "scoring_method": "levenshtein",
            "summary_scores": {
                "by-field": {f"field_{i}": {"scores": {"f1": 0.5}} for i in range(12)}
            },
        }]
        return {
            corpus: {"n": 5, "aggregated": aggregated} for corpus in self.CORPORA
        }

    def _report(self, budget=None, location=""):
        fields = [f"field_{i}" for i in range(12)]
        return _render_report(
            self._results(), fields, {field: "string" for field in fields}, None,
            budget, location,
        )

    def test_the_full_report_carries_every_corpus(self):
        report = self._report()
        for corpus in self.CORPORA:
            assert f"### {corpus} " in report

    def test_the_budgeted_report_stays_within_it(self):
        assert len(self._report(budget=3000)) <= 3000

    def test_the_budgeted_report_names_what_it_dropped(self):
        report = self._report(budget=3000, location="in the [job summary](http://x/1)")
        dropped = [c for c in self.CORPORA if f"### {c} " not in report]
        assert dropped
        assert ", ".join(dropped) in report
        assert "The full report is in the [job summary](http://x/1)." in report


class TestScoringLimitedToTheModeDocuments:
    def test_only_the_given_documents_are_scored(self, tmp_path: Path):
        run_dir = tmp_path / "run"
        for record_id in ("d1", "d2"):
            pred = run_dir / "predictions" / "c" / f"{record_id}.tei.xml"
            pred.parent.mkdir(parents=True, exist_ok=True)
            pred.write_text("<TEI/>")
            gold = tmp_path / "data" / "train" / "c" / f"{record_id}.jats.xml"
            gold.parent.mkdir(parents=True, exist_ok=True)
            gold.write_text("<article/>")
        config = {
            "dataset": {"splits": {"train": {"c": {"file": "c.parquet"}}}},
            "fields": ["title"],
            "scoring": {"default_methods": ["exact"]},
        }
        score = {
            "field_name": "title", "scoring_type": "string", "scoring_method": "exact",
            "match_score": {"true_positive": 1, "false_positive": 0, "false_negative": 0},
        }
        with patch("benchmarks.score.prepare_judge"), \
                patch("benchmarks.score._score_pair", return_value=[score]):
            run_score(config, run_dir, tmp_path / "data", out_path=None,
                      split_override="train", record_ids={("c", "d1")})
        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["scored_documents"] == {"c": ["d1"]}
        assert summary["corpora"]["c"]["n"] == 1


class TestScoringOneFormat:
    CONFIG = {
        "dataset": {"splits": {"train": {"c": {"file": "c.parquet"}}}},
        "fields": ["title"],
        "scoring": {"default_methods": ["exact"]},
    }
    SCORE = {
        "field_name": "title", "scoring_type": "string", "scoring_method": "exact",
        "match_score": {"true_positive": 1, "false_positive": 0, "false_negative": 0},
    }

    def _run(self, tmp_path: Path, names, **kwargs) -> Tuple[dict, MagicMock]:
        run_dir = tmp_path / "run"
        for name in names:
            pred = run_dir / "predictions" / "c" / name
            pred.parent.mkdir(parents=True, exist_ok=True)
            pred.write_text(name)
            gold = tmp_path / "data" / "train" / "c" / f"{name.split('.')[0]}.jats.xml"
            gold.parent.mkdir(parents=True, exist_ok=True)
            gold.write_text("<article/>")
        with patch("benchmarks.score.prepare_judge"), \
                patch("benchmarks.score._score_pair", return_value=[self.SCORE]) as score_pair:
            run_score(self.CONFIG, run_dir, tmp_path / "data", out_path=None,
                      split_override="train", **kwargs)
        return json.loads((run_dir / "summary.json").read_text()), score_pair

    def test_should_score_each_record_once_in_the_named_format(self, tmp_path: Path):
        summary, score_pair = self._run(
            tmp_path, ["d1.tei.xml", "d1.jats.xml", "d2.tei.xml"], prediction_format="jats"
        )
        assert summary["scored_documents"] == {"c": ["d1"]}
        assert summary["prediction_format"] == "jats"
        assert [call.args[1] for call in score_pair.call_args_list] == [b"d1.jats.xml"]

    def test_should_name_the_format_every_prediction_shares(self, tmp_path: Path):
        summary, _ = self._run(tmp_path, ["d1.tei.xml", "d2.tei.xml"])
        assert summary["prediction_format"] == "tei"

    def test_should_name_no_format_where_records_differ(self, tmp_path: Path):
        summary, _ = self._run(tmp_path, ["d1.tei.xml", "d2.jats.xml"])
        assert "prediction_format" not in summary
