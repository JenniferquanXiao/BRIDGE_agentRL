import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

from bridge_eval.cohort import select
from bridge_eval.evidence_coverage import annotation_titles, score_searches, title_key
from bridge_eval.failure_analysis import flags, load_judgments
from bridge_eval.inputs import aligned
from bridge_eval.metrics import evaluate, reference_scores
from bridge_eval.visualization import figure, table


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "agent.jsonl"
HAS_SCHEMA = importlib.util.find_spec("jsonschema") is not None


def search(*titles):
    return {"results": [{"title": t, "visible": True} for t in titles]}


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def write(self, rows, name="input.jsonl"):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def sample(self, **kwargs):
        return evaluate(EXAMPLE, dataset="hotpotqa", **kwargs)

    def test_titles(self):
        self.assertEqual(title_key(' "Ｆoo_&amp;  Bar" '), "foo & bar")
        self.assertNotEqual(title_key("Paris (Texas)"), title_key("Paris"))
        self.assertEqual(annotation_titles({"supporting_facts": [["A", 0], ["a", 1]]}), {"a"})
        self.assertEqual(annotation_titles({"supporting_facts": {"title": ["A"]}}), {"a"})
        self.assertEqual(annotation_titles({"paragraphs": [
            {"title": "x", "is_supporting": False}, {"title": "A", "is_supporting": True}]}), {"a"})

    def test_failed_first_and_duplicate_titles(self):
        turns = [{"failed": True, "results": []}, search("A", "a"), search("A")]
        row = score_searches(turns, {"a", "b"})
        self.assertFalse(row["first_hit_at_3"])
        self.assertTrue(row["any_search_hit"])
        self.assertFalse(row["complete_coverage"])
        self.assertEqual(row["new_support_by_turn"], [[], ["a"], []])
        self.assertEqual(row["search_turns"], 3)

    def test_visible_after_truncation(self):
        turn = search("A")
        turn["results"][0]["visible"] = False
        r = score_searches([turn], {"a"})
        self.assertTrue(r["first_hit_at_3"])
        self.assertFalse(r["any_search_hit"])

    def test_invalid_results(self):
        for turn in [search("a", "b", "c", "d"), {"results": [{"title": "a", "visible": "false"}]},
                     {"results": [{"title": "a"}]}, dict(search("a"), failed=True)]:
            with self.assertRaises((KeyError, ValueError)):
                score_searches([turn], {"a"})

    def test_aligned(self):
        obs = 'Doc 1(Title: "A") mentions B. Doc 2(Title: "B"'
        event = {"action": "<search>x</search>", "rebuttal_visible_observation": obs,
                 "rebuttal_next_generation_context": "prompt" + obs,
                 "bilevel_events": [{"query": "x", "visible_topk": 3,
                                     "contents": ['"A"\nbody', '"B"\nbody', 'C', 'D']}]}
        row = {"identity": {"dataset": "hotpotqa", "question_id": "q", "question": "?",
                            "gold_support_titles": ["A", "B"]},
               "original_trace": {"tool_interact_info": [event]}}
        docs = aligned(row)["searches"][0]["results"]
        self.assertEqual([d["visible"] for d in docs], [True, False, False])
        event["rebuttal_next_generation_context"] = ""
        self.assertFalse(any(d["visible"] for d in aligned(row)["searches"][0]["results"]))
        del event["rebuttal_visible_observation"]
        with self.assertRaises(ValueError):
            aligned(row)

    def test_consumed_text(self):
        obs = "\n<information>Doc 1(Title: A) Claim here.</information>"
        event = {"action": "<search>x</search>", "rebuttal_visible_observation": obs,
                 "rebuttal_next_generation_context": "prompt" + obs,
                 "bilevel_events": [{"query": "x", "visible_topk": 3,
                                     "contents": ["A\nClaim here. Secret suffix", "B", "C"]}]}
        row = {"identity": {"dataset": "hotpotqa", "question_id": "q", "question": "?",
                            "gold_support_titles": ["A"], "accepted_answers": ["z"]},
               "original_trace": {"tool_interact_info": [event], "score": 0,
                                  "output": "query" + obs + "<answer>b</answer>"}}
        converted = aligned(row, judging=True)
        self.assertEqual(converted["searches"][0]["policy_before"], "query")
        self.assertEqual(converted["answer"], "b")
        self.assertNotIn("Secret", str(converted))
        row["original_trace"]["output"] = "missing"
        with self.assertRaises(ValueError):
            aligned(row, judging=True)

    def test_exact_join(self):
        pred = self.write([{"id": "one", "searches": [search("a")]}])
        ann = self.write([{"_id": "one", "supporting_facts": [["A", 1]]}], "gold.jsonl")
        self.assertEqual(evaluate(pred, dataset="hotpotqa", annotations=ann)[0]["macro"]["complete_coverage"], 100)
        for ids in [["one", "two"], ["other"], ["one", "one"]]:
            self.write([{"id": x, "supporting_titles": ["A"]} for x in ids], "gold.jsonl")
            with self.assertRaises(ValueError):
                evaluate(pred, dataset="hotpotqa", annotations=ann)

    def test_denominators(self):
        rows = [{"id": i, "dataset": "a", "searches": [], "supporting_titles": ["A"]} for i in range(3)]
        rows.append({"id": 0, "dataset": "b", "searches": [search("a")], "supporting_titles": ["a"]})
        result = evaluate(self.write(rows))[0]
        self.assertEqual(result["macro"]["first_hit_at_3"], 50)
        self.assertEqual(result["macro"]["search_turns"], .5)
        self.assertEqual(result["datasets"]["a"]["counts"]["no_search"], 3)

    def test_missing_and_partial(self):
        row = {"id": "0", "searches": []}
        report = evaluate(self.write([row]), dataset="sample")[0]
        self.assertEqual(report["macro"], {"search_turns": 0.0})
        for bad in [[row, row], [row, dict(row, id="1", supporting_titles=["X"])],
                    [dict(row, supporting_titles=[])], []]:
            with self.assertRaises(ValueError):
                evaluate(self.write(bad), dataset="sample")

    def test_demo_report(self):
        report, outcomes, examples = self.sample()
        self.assertEqual(report["macro"]["complete_coverage"], 50)
        self.assertEqual(report["macro"]["search_turns"], 1.25)
        self.assertNotIn("bridge", report)
        self.assertNotIn("missing_error", report["macro"])
        self.assertEqual(len(outcomes), 4)
        self.assertEqual(len(examples), 3)
        self.assertNotIn("BRIDGE", table(report))
        ElementTree.fromstring(figure(report))
        with self.assertRaises(ValueError):
            self.sample(compare=True)
        with self.assertRaises(ValueError):
            select(EXAMPLE, "hotpotqa")

    def test_reference(self):
        ref, macro = reference_scores()
        self.assertEqual([round(x, 2) for x in macro.values()], [69.4, 76.27, 33.27, 1.92, 35.53])
        with (ROOT / "cohort.csv").open() as f:
            records = list(csv.DictReader(f))
        for ds, value in ref.items():
            hashes = sorted(r["sha256"] for r in records if r["dataset"] == ds)
            self.assertEqual(len(set(hashes)), 500)
            self.assertEqual(hashlib.sha256("\n".join(hashes).encode()).hexdigest(), value["sha256"])
        report = dict(bridge=macro, macro=macro, datasets=ref, questions=1500)
        self.assertIn("| BRIDGE | Your agent |", table(report))
        ElementTree.fromstring(figure(report))

    def test_blind_requests(self):
        out = io.StringIO()
        self.sample(export=out)
        requests = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual(len(requests), 6)
        for r in requests:
            if r["stage"] == "evidence":
                self.assertNotIn("final_answer", r["input"])
                self.assertNotIn("benchmark_correct", r["input"])
                self.assertNotIn("Elm Hill", str(r["input"]["passages"]))

    def test_success_does_not_count_as_error(self):
        self.assertFalse(flags(True, {"evidence": {"evidence_status": "none"}})["missing_error"])
        self.assertIsNone(flags(False, {})["misleading_error"])

    @unittest.skipUnless(HAS_SCHEMA, "requires jsonschema")
    def test_offline(self):
        judgments = load_judgments(ROOT / "examples" / "judgments.jsonl")
        report, rows, _ = self.sample(judgments=judgments)
        for metric in ["missing_error", "misleading_error"]:
            self.assertEqual(report["macro"][metric], [25, 25])
            self.assertTrue(rows[1][metric])
        del judgments["attribution", rows[1]["attribution_case"]]
        self.assertEqual(self.sample(judgments=judgments)[0]["macro"]["misleading_error"], [0, 25])
        judgments["attribution", "stale"] = {}
        with self.assertRaises(ValueError):
            self.sample(judgments=judgments)

    @unittest.skipUnless(HAS_SCHEMA, "requires jsonschema")
    def test_wrong_citation(self):
        judgments = load_judgments(ROOT / "examples" / "judgments.jsonl")
        link = next(r for r in judgments.values() if r.get("suspected_misleading"))["adoption_links"][0]
        for bad in ["T2_S001", "unknown"]:
            link["evidence_quote"]["span_id"] = bad
            with self.assertRaises(ValueError):
                self.sample(judgments=judgments)
