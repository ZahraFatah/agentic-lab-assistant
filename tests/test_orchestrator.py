import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labagent import authors, lab_data, orchestrator
from labagent.llm import CutOff
from labagent.ollama import ModelError
from labagent.orchestrator_eval import score_data, score_route, stand_ins

TABLE = lab_data.Table.load(ROOT / "eval" / "sample_volunteers.csv", ROOT / "eval" / "sample_files.csv")


def scripted(*answers):
    """A stand-in for the model: gives the answers in order and remembers what it was asked."""
    steps, asked = iter(answers), []

    def chat(system, user, schema):
        asked.append(user)
        answer = next(steps)
        if isinstance(answer, Exception):
            raise answer
        return answer
    chat.asked = asked
    return chat


def plan(*steps, decision="answer", clarify=""):
    return {"thought": "", "decision": decision, "clarify": clarify,
            "steps": [{"part": q, "agent": a, "question": q} for a, q in steps]}


def query(conditions=(), show=(), volunteers=(), visit="any", group="any", answerable=True, purpose="list"):
    return {"thought": "", "purpose": purpose, "answerable": answerable, "volunteers": list(volunteers), "visit": visit, "group": group,
            "conditions": [dict(zip(("field", "operator", "value"), c)) for c in conditions], "show": list(show)}


class PlanTest(unittest.TestCase):
    def test_a_bad_plan_is_sent_back_with_the_reason(self):
        chat = scripted(plan(), plan(("tutor", "reworded")))
        result = orchestrator.ask("What is EF?", chat, stand_ins(None))
        self.assertIn("needs 1 to 3 steps", chat.asked[1])
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["steps"][0]["question"], "What is EF?")  # the person's own words

    def test_two_steps_for_one_agent_become_the_whole_question(self):
        result = orchestrator.ask("a and b", scripted(plan(("tutor", "a"), ("tutor", "b"))), stand_ins(None))
        self.assertEqual([s["question"] for s in result["steps"]], ["a and b"])

    def test_and_why_is_not_a_question_for_another_agent(self):
        split = plan(("curator", "Which data are best"), ("tutor", "and why"))
        result = orchestrator.ask("Which data are best, and why?", scripted(split), stand_ins(None))
        self.assertEqual([s["question"] for s in result["steps"]], ["Which data are best, and why?"])

    def test_a_split_question_keeps_the_persons_words_when_it_can(self):
        split = plan(("tutor", "Explain IQ data"), ("curator", "who has it"))
        for step in split["steps"]:
            step["question"] = "reworded"
        result = orchestrator.ask("Explain IQ data and who has it", scripted(split), stand_ins(None))
        self.assertEqual([s["question"] for s in result["steps"]], ["Explain IQ data", "reworded"])

    def test_plans_that_cannot_run_are_rejected(self):
        for bad in (plan(("tutor", "a"), ("tutor", "b")), plan(("tutor", " ")), plan(("curator", "volunteer 901?")),
                    plan(("tutor", "question"), ("curator", "a question")), plan(("tutor", "a"), ("curator", "x")),
                    plan(decision="clarify"), plan(("tutor", "a"), decision="out_of_scope")):
            self.assertIsNotNone(orchestrator.check_plan(bad, "a question"))

    def test_two_bad_plans_stop_with_an_error(self):
        for bad in (plan(), CutOff("The answer reached the length limit.")):
            result = orchestrator.ask("q", scripted(bad, bad), stand_ins(None))
            self.assertEqual((result["status"], result["steps"]), ("failed", []))
            self.assertIn("No valid plan after 2 tries", orchestrator.report(result))

    def test_a_missing_model_is_reported(self):
        result = orchestrator.ask("q", scripted(ModelError("Cannot reach Ollama")), stand_ins(None))
        self.assertIn("Cannot reach Ollama", orchestrator.report(result))

    def test_a_failing_agent_does_not_hide_the_others(self):
        chat = scripted(plan(("tutor", "a"), ("curator", "b")))
        result = orchestrator.ask("a and b", chat, stand_ins("tutor"))
        text = orchestrator.report(result)
        self.assertEqual(result["status"], "partly")
        self.assertIn("RuntimeError: stopped on purpose", text)
        self.assertIn("answer of the curator", text)
        self.assertIn("Only part", text)

    def test_agent_lines_are_passed_on_unchanged(self):
        line = '1. EF is ...\n   quote:  "word for word"'
        agents = {"tutor": lambda q: {"answered": True, "lines": [line]}}
        self.assertIn(line, orchestrator.report(orchestrator.ask("q", scripted(plan(("tutor", "q"))), agents)))

    def test_no_agent_runs_when_unclear_or_out_of_scope(self):
        for decision in ("clarify", "out_of_scope"):
            result = orchestrator.ask("q", scripted(plan(decision=decision, clarify="Which?")), {})
            self.assertEqual((result["status"], result["steps"]), (decision, []))


class LabDataTest(unittest.TestCase):
    def matched(self, **parts):
        return lab_data.run_query(TABLE, query(**parts))["volunteers"]

    def test_queries_give_the_right_volunteers(self):
        self.assertEqual(self.matched(conditions=[("MRI images", "=", 0)]), ["902"])  # 901 has one at PRE
        self.assertEqual(self.matched(conditions=[("MRI images", ">", 0)], visit="POST"), ["903"])
        self.assertEqual(self.matched(conditions=[("IQ files", ">", 0)], group="700s"), ["701"])

    def test_the_answer_shows_its_evidence(self):
        result = lab_data.run_query(TABLE, query([("MRI images", "=", 0)], visit="POST"))
        text = "\n".join(result["lines"])
        self.assertIn("Read as: MRI images = 0 and visit POST", text)
        self.assertIn("901 POST: MRI images 0", text)
        self.assertIn("no row for visit POST: 701, 702, 902", text)

    def test_folders_are_named_with_their_copies(self):
        shown = lab_data.run_query(TABLE, query([("MRI images", ">", 0), ("ultrasound images", ">", 0)],
                                                [lab_data.FOLDERS]))
        text = "\n".join(shown["lines"])
        self.assertEqual(shown["volunteers"], ["701", "702", "901"])
        self.assertIn("MRI: Scans\\All\\MF0901-PRE (3 files)", text)
        self.assertIn("copies: 1 other folder(s) hold only files that are also here\n", text)
        self.assertIn("ALSO CHECK: Scans\\Later\\MF0901-PRE (1 file(s)", text)
        self.assertIn("ultrasound: Echo\\MF0901\\Pre-Training (2 files)", text)  # IQ and Images together
        self.assertIn("MRI: none for this visit", text)
        self.assertIn("1 of them all of these files", text)
        self.assertIn("original is not known", text)

    def test_wrong_queries_are_rejected(self):
        def problem(question, **parts):
            return lab_data.check_query(query(**parts), question, TABLE)
        self.assertIn("not written", problem("Who has MRI?", volunteers=["901"], show=["MRI images"]))
        self.assertIn("does not use it", problem("Does volunteer 0901 have MRI?", show=["MRI images"]))
        self.assertIn("not written", problem("Who has MRI?", show=["MRI images"], visit="POST"))
        group = lab_data.ask("700s with MRI?", TABLE, scripted(query([("MRI images", ">", 0)], volunteers=["700s"])))
        self.assertEqual(group["volunteers"], ["701", "702"])
        self.assertIn("matches everyone", problem("Who has IQ files?", show=["IQ files"]))
        self.assertIn("names the visit", problem("Who has PRE MRI?", show=["MRI images"]))
        self.assertIn("nothing to show", problem("Who?"))
        self.assertIn("is about ['IQ']", problem("Who has IQ files?", conditions=[("echo tracings", ">", 0)]))
        self.assertIn("does have these fields", problem("Which slice spacing?", answerable=False))
        self.assertIsNone(problem("Does ZQ0901 have MRI?", volunteers=["ZQ0901"], show=["MRI images"]))

    def test_unknown_volunteers_and_missing_fields_are_said(self):
        self.assertIn("Not in the table: 905", lab_data.run_query(TABLE, query(volunteers=["905"]))["lines"])
        self.assertFalse(lab_data.ask("How old?", TABLE, scripted(query(answerable=False)))["answered"])


    def test_the_best_data_are_ranked_by_a_rule(self):
        result = lab_data.run_query(TABLE, query(purpose="recommend"))
        text = "\n".join(result["lines"])
        self.assertEqual(result["volunteers"], ["901", "701", "702"])
        self.assertIn("701 PRE: MRI slice spacing 5 mm", text)
        self.assertIn("BELOW THE WISH LIST: echo observers, MRI observers", text)
        self.assertIn("in the same order: 901 PRE", text)
        asked = lab_data.ask("Which MRI data are best?", TABLE, scripted(query(answerable=False)))
        self.assertEqual(asked["volunteers"], result["volunteers"])  # the question decides, not the model


class AuthorTest(unittest.TestCase):
    PAGES = {"b.pdf": "A title Ana B. Smitha, Joe Doeb Abstract. We follow Lee.", "a.pdf": "Title Ana Smith",
             "c.pdf": "Other Joe Doe Abstract. As Ana Smith wrote", "d.pdf": "no heading " * 200}

    def test_only_the_author_part_counts(self):
        text = "\n".join(authors.find_papers(["ana"], self.PAGES)["lines"])
        self.assertIn("2 of 4 papers", text)
        self.assertLess(text.index("a.pdf"), text.index("b.pdf"))
        self.assertNotIn("c.pdf", text)
        self.assertIn("could not be read for 1: d.pdf", text)
        self.assertIn("1 of 4", authors.find_papers(["Smith", "Joe"], self.PAGES)["lines"][1])
        self.assertFalse(authors.find_papers(["Lee"], self.PAGES)["answered"])

    def test_a_name_must_come_from_the_question(self):
        chat = scripted({"names": ["Bob"]}, {"names": ["Ana"]})
        self.assertEqual(authors.names_asked("Papers by Ana?", chat), ["Ana"])
        self.assertIn("not written in the question", chat.asked[1])


class EvaluationTest(unittest.TestCase):
    def test_the_score_can_fail(self):
        item = {"kind": "routing", "question": "q", "expected": ["curator"]}
        self.assertTrue(score_route(item, scripted(plan(("curator", "q"))))["ok"])
        self.assertFalse(score_route(item, scripted(plan(("tutor", "q"))))["ok"])
        item = {"question": "Who has no MRI?", "volunteers": ["902"]}
        self.assertTrue(score_data(item, TABLE, scripted(query([("MRI images", "=", 0)])))["ok"])
        self.assertFalse(score_data(item, TABLE, scripted(query([("IQ files", "=", 0)])))["ok"])

    def test_the_questions_are_well_formed_and_not_in_the_prompts(self):
        routes = json.loads((ROOT / "eval" / "orchestrator.json").read_text(encoding="utf-8"))
        data = json.loads((ROOT / "eval" / "lab_data.json").read_text(encoding="utf-8"))
        for item in routes:
            for answer in item["expected"]:
                self.assertTrue(answer in ("clarify", "out_of_scope") or set(answer.split("+")) <= set(orchestrator.AGENTS))
        for item in routes + data:
            self.assertNotIn(item["question"].lower(), (orchestrator.PLAN + lab_data.QUERY).lower())


if __name__ == "__main__":
    unittest.main()
