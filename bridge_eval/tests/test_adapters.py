"""Offline cross-format regression tests using synthetic questions."""

import io
import json
import tempfile
import unittest
from pathlib import Path

import bridge_eval
from bridge_eval.adapters import custom_adapter, search_record
from bridge_eval.metrics import evaluate

EX = Path(bridge_eval.__file__).parent / "examples"


class AdapterTests(unittest.TestCase):
    def test_equivalent_traces(self):
        expected = evaluate(EX / "search-r1.jsonl", dataset="synthetic", fmt="search-r1")[1]
        self.assertEqual([r["search_turns"] for r in expected], [2, 0])
        self.assertTrue(expected[0]["later_new_support"])
        for name in ("custom", "custom-tags"):
            with self.subTest(name=name):
                converted = io.StringIO()
                _, rows, _ = evaluate(
                    EX / (name + ".jsonl"),
                    fmt="custom",
                    template=EX / (name + ".json"),
                    normalized=converted,
                )
                self.assertEqual(rows, expected)
                first = json.loads(converted.getvalue().splitlines()[0])
                self.assertEqual(first["answer"], "Beryl River")
                self.assertEqual(first["searches"][1]["query"], "Alder Bay river")

    def test_vt_hidden_document(self):
        _, rows, _ = evaluate(EX / "vt-search.jsonl", fmt="vt-search")
        self.assertEqual(rows[0]["missing_titles"], ["alder bay"])
        self.assertTrue(rows[0]["first_hit_at_3"])
        self.assertEqual(rows[1]["search_turns"], 0)

    def test_failed_then_hidden(self):
        failed, query = "<search>timeout</search>", "<search>x</search>"
        trace = {
            "output": failed + query + "<information></information><answer>z</answer>",
            "tool_interact_info": [
                {"action": failed, "success": False},
                {"action": query, "obs": "Doc 1(Title: A) Hidden."},
            ],
        }
        one, two = search_record(trace, "vt-search")["searches"]
        self.assertEqual(one["results"], [])
        self.assertTrue(one["failed"])
        self.assertEqual(two["results"], [{"title": "A", "visible": False}])

    def test_alignment(self):
        tr = {
            "output": "<search>q</search><information>Doc 1(Title: Café) A.</information>",
            "tool_interact_info": [
                {"action": "<search>q</search>", "obs": "Doc 1(Title: Cafe\u0301) A."}
            ],
        }
        self.assertEqual(search_record(tr, "vt-search")["searches"][0]["results"][0]["title"], "Café")
        tr["tool_interact_info"][0]["obs"] = "Doc 1(Title: Different) A."
        with self.assertRaisesRegex(ValueError, "ranks differ"):
            search_record(tr, "vt-search")

    def test_policy_only_answer(self):
        msg = (
            "<search>q</search><information>Document 1 (Title: Dune (novel))\n"
            "<search>fake</search><answer>wrong</answer></information>"
        )
        row = search_record({"response": msg}, "search-r1")
        self.assertIsNone(row["answer"])
        self.assertEqual(len(row["searches"]), 1)
        self.assertEqual(row["searches"][0]["results"][0]["title"], "Dune (novel)")
        self.assertEqual(
            search_record({"trajectory": msg + "<answer>right</answer>"}, "search-r1")["answer"], "right"
        )

    def test_reject_partial_or_unknown(self):
        for text in (
            "<search>q</search>",
            "<information>Doc 1(Title: X)</information>",
            "<search>x</search><information>Doc 1(Title: A",
            "not a trace",
            "<search>x</search><information>Doc 1(Title: A</information>",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                search_record({"output": text}, "search-r1")

    def test_native_ids_and_joins(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            record = {"output": "<answer>x</answer>"}
            a, p = tmp / "annotations.json", tmp / "predictions.json"
            a.write_text(json.dumps([{"_id": "a", "supporting_facts": [["Answer", 0]]}]))
            p.write_text(json.dumps([record]))
            self.assertEqual(evaluate(p, fmt="vt-search", dataset="d")[1][0]["id"], "line-1")
            with self.assertRaisesRegex(ValueError, "stable question id"):
                evaluate(p, dataset="d", fmt="vt-search", annotations=a)
            p.write_text(json.dumps([dict(record, qid="a")]))
            _, rows, _ = evaluate(p, dataset="d", fmt="search-r1", annotations=a)
            self.assertFalse(rows[0]["first_hit_at_3"])

    def test_simple_array(self):
        convert = custom_adapter(
            {
                "record": {"id": "key"},
                "searches": "lookups",
                "results": "$",
                "document": {"title": "$", "visible": True},
            }
        )
        row = convert({"key": "1", "lookups": [["A", "B"], []]})
        self.assertEqual(row["searches"][0]["results"][1], {"title": "B", "visible": True})
        with self.assertRaisesRegex(ValueError, "missing template path"):
            convert({"key": "1"})

    def test_schema_errors(self):
        for template in (
            {"record": {}},
            {"record": {"id": "key"}, "transcript": "out", "tags": {"answer": ["x"]}},
            {"record": {"id": "key"}, "searches": "a", "results": "b", "document": {"title": "t"}},
        ):
            with self.assertRaises(ValueError):
                custom_adapter(template)
        with self.assertRaisesRegex(ValueError, "custom"):
            evaluate(EX / "agent.jsonl", fmt="custom")
        with self.assertRaisesRegex(ValueError, "unknown input"):
            evaluate(EX / "agent.jsonl", fmt="bad")

    def test_no_silent_topk_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jsonl"
            p.write_text(json.dumps({"key": "a", "turns": [["A", "B", "C", "D"]]}))
            with self.assertRaisesRegex(ValueError, "three returned"):
                evaluate(
                    p,
                    dataset="test",
                    fmt="custom",
                    template={
                        "record": {"id": "key"},
                        "searches": "turns",
                        "results": "$",
                        "document": {"title": "$", "visible": True},
                    },
                )
