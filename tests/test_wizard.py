import unittest

from streamlit.testing.v1 import AppTest

from monitoring_tool.contracts import ROOT
from monitoring_tool.records import make_demo
from monitoring_tool.ui_widgets import GUIDE_CONFIG_KEY, GUIDE_SOURCE, REPORT_SOURCE_KEY
from monitoring_tool.wizard import recommend_mode, required_data


class WizardTests(unittest.TestCase):
    def test_recommends_modes_supported_by_inputs_and_resources(self):
        self.assertIn("reference", required_data("context_precision", "basic"))
        self.assertNotIn("reference", required_data("context_precision", "llm"))
        self.assertEqual(recommend_mode(("context_precision",), {"qa", "chunks"}, {"bge", "cross_encoder"}), "nlp")
        self.assertEqual(recommend_mode(("faithfulness", "dir"), {"qa", "context", "group_cases"}, {"nli"}), "nlp")
        self.assertEqual(recommend_mode(("consistency_check",), {"qa", "repeats"}, set()), "basic")

    def test_pilots_and_applies_guided_configuration_to_attachment(self):
        app = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
        self.assertEqual([tab.label for tab in app.tabs], ["附件九產製", "監測設定精靈", "監測設定"])
        app.selectbox(key="wizard-scenario").select("其他生成式應用").run()
        app.multiselect(key="wizard-goals-其他生成式應用").select("consistency_check").run()
        app.multiselect(key="wizard-data").set_value(["qa", "repeats"]).run()

        demo = ROOT / "upload_demo" / "LLM 使用紀錄_demo.xlsx"
        pilot = next(upload for upload in app.get("file_uploader") if upload.key.startswith("wizard-pilot-"))
        pilot.upload(demo.name, demo.read_bytes()).run()
        app.button(key="wizard-pilot-consistency_check-basic-xlsx-run").click().run()
        self.assertFalse(app.exception)
        app.number_input(key="wizard-threshold-consistency_check-basic").set_value(70.0).run()
        self.assertTrue(any("未通過 3 題" in item.value for item in app.markdown))

        app.number_input(key="wizard-tolerance-consistency_check").set_value(2).run()
        app.text_input(key="wizard-project-id").set_value("news-demo").run()
        downloads = {button.label for button in app.tabs[1].get("download_button")}
        self.assertTrue({"下載監測設定檔", "下載使用紀錄空白範本", "下載 LLM 使用紀錄 demo"}.issubset(downloads))
        app.button(key="wizard-apply").click().run()
        self.assertEqual(app.radio(key=REPORT_SOURCE_KEY).value, GUIDE_SOURCE)
        config = app.session_state[GUIDE_CONFIG_KEY]
        settings = config["metrics"]["consistency_check"]
        self.assertEqual(settings, {"mode": "basic", "threshold": 0.7, "target": {"operator": ">=", "value": 0.9}})

        report = next(upload for upload in app.get("file_uploader") if upload.key == "monitor-xlsx")
        filename, content = next(iter(make_demo(config).items()))
        report.upload(filename, content).run()
        next(button for button in app.button if button.label == "驗證使用紀錄").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("驗證通過" in element.value for element in app.success))
