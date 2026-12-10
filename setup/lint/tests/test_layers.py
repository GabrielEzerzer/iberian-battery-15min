# Tests for the ib15 import and layer rules: each rule fires on a bad sample and stays quiet on a good one.
import importlib.util
import re
import shutil
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
RULES = PACK / "rules" / "iberian-battery-15min-layers.yml"
loader = SourceFileLoader("ratchet", str(PACK / "ratchet"))
ratchet = importlib.util.module_from_spec(importlib.util.spec_from_loader("ratchet", loader))
loader.exec_module(ratchet)
AST_GREP = shutil.which("ast-grep")

CASES = {
    "ib15-layer-omie": (
        "src/ib15/omie.py",
        ("from ib15.dataset import BuildError\n", "from ib15 import dataset\n", "from . import dataset\n"),
        "import urllib.request\nfrom datetime import date\n",
    ),
    "ib15-layer-dataset": (
        "src/ib15/dataset.py",
        (
            "from ib15.battery import POWER_MW\n",
            "from ib15 import omie, battery\n",
            "from . import battery\n",
            "from ib15 import (\n    omie,\n    battery,\n)\n",
            "import ib15.omie, ib15.battery\n",
            "import ib15.omie as o, ib15.battery as b\n",
        ),
        "from ib15.omie import FILE_RE, read_day\nimport ib15.omie\nfrom ib15 import omie\n"
        "from .omie import read_day\nfrom ib15 import (\n    omie,\n)\nimport ib15.omie as o\n",
    ),
    "ib15-layer-battery-weather": (
        "src/ib15/weather.py",
        (
            "from ib15.battery import SPECS\n",
            "from ib15 import dataset, battery\n",
            "from .battery import SPECS\n",
            "from ib15 import (\n    dataset,\n    battery,\n)\n",
            "import ib15.dataset, ib15.battery\n",
            "import ib15.battery as omie\n",
        ),
        "from ib15.dataset import BuildError\nfrom ib15.omie import MADRID\nfrom ib15 import dataset\n"
        "from ib15 import (\n    omie,\n    dataset,\n)\nfrom .dataset import BuildError\n",
    ),
    "ib15-layer-eda": (
        "src/ib15/eda.py",
        (
            "from ib15 import forecast\n",
            "from .forecast import run\n",
            "from ib15 import (\n    battery,\n    forecast,\n)\n",
        ),
        "from ib15.battery import DURATIONS_H\nfrom ib15.weather import LOCATIONS\n"
        "from ib15 import (\n    battery,\n    weather,\n)\n",
    ),
    "ib15-library-imports-no-cli": (
        "src/ib15/forecast.py",
        ("from ib15.cli import main\n", "from .cli import main\n", "from ib15 import (\n    eda,\n    cli,\n)\n"),
        "from ib15.eda import quarter_deviation\nfrom ib15 import (\n    battery,\n    eda,\n)\n",
    ),
    "ib15-library-imports-no-tests": (
        "src/ib15/battery.py",
        ("import pytest\n",),
        "import numpy as np\n",
    ),
    "ib15-network-only-in-omie": (
        "src/ib15/weather.py",
        ("import urllib.request\n", "from urllib import (\n    parse,\n    request,\n)\n"),
        "from urllib.parse import urlencode\nfrom ib15.omie import http_get\n",
    ),
    "ib15-settings-only-in-cli": (
        "src/ib15/battery.py",
        ("import os\n\nDATA = os.environ.get('IB15_DATA_DIR')\n", "from os import (\n    path,\n    environ,\n)\n"),
        "import os\n\nNAME = os.path.basename('a/b')\n",
    ),
    "ib15-plots-only-in-eda": (
        "src/ib15/forecast.py",
        ("import matplotlib.pyplot as plt\n",),
        "import numpy as np\n",
    ),
    "ib15-lp-only-in-battery": (
        "src/ib15/forecast.py",
        ("from scipy.optimize import linprog\n", "from scipy import (\n    stats,\n    optimize,\n)\n"),
        "from scipy.stats import kendalltau\n",
    ),
    "ib15-tests-load-fixtures-through-conftest": (
        "tests/test_parse.py",
        ("from pathlib import Path\n\nRAW = Path(__file__).parent / 'fixtures'\n",),
        "from conftest import FIXTURES\n\nRAW = FIXTURES / 'marginalpdbc_20251001.1'\n",
    ),
}

ALLOWED_HOME = {
    "ib15-layer-battery-weather": (
        "src/ib15/battery.py",
        "from ib15 import dataset\nfrom ib15 import omie\nimport ib15.omie, ib15.dataset\n",
    ),
    "ib15-network-only-in-omie": ("src/ib15/omie.py", "import urllib.request\nimport urllib.error\n"),
    "ib15-settings-only-in-cli": ("src/ib15/cli.py", "import argparse\nimport os\n\nD = os.environ.get('X')\n"),
    "ib15-plots-only-in-eda": ("src/ib15/eda.py", "import matplotlib\nimport matplotlib.pyplot as plt\n"),
    "ib15-lp-only-in-battery": ("src/ib15/battery.py", "from scipy.optimize import linprog\n"),
    "ib15-library-imports-no-cli": ("src/ib15/__main__.py", "from ib15.cli import main\n"),
    "ib15-tests-load-fixtures-through-conftest": (
        "tests/conftest.py",
        "from pathlib import Path\n\nFIXTURES = Path(__file__).parent / 'fixtures'\n",
    ),
}


def findings(path, text):
    added = set(range(1, text.count("\n") + 2))
    return [tuple(found.split(": ", 1)) for _, _, found in ratchet.rule_findings(AST_GREP, {path: (text, added)})]


def rules_hit(path, text):
    return {rule for rule, _ in findings(path, text) if rule.startswith("ib15-")}


@unittest.skipUnless(AST_GREP, "ast-grep is not on PATH; install it with `pip install ast-grep-cli==0.51.1`")
class Layers(unittest.TestCase):
    def test_each_rule_fires_on_a_bad_sample(self):
        for rule, (path, bads, _) in CASES.items():
            for bad in bads:
                with self.subTest(rule=rule, bad=bad):
                    self.assertIn(rule, rules_hit(path, bad))

    def test_no_rule_fires_on_a_good_sample(self):
        for rule, (path, _, good) in CASES.items():
            with self.subTest(rule=rule):
                self.assertEqual(rules_hit(path, good), set())

    def test_the_allowed_home_of_each_import_passes(self):
        for rule, (path, text) in ALLOWED_HOME.items():
            with self.subTest(rule=rule):
                self.assertEqual(rules_hit(path, text), set())

    def test_every_rule_has_a_case(self):
        ids = set(re.findall(r"(?m)^id: (\S+)$", RULES.read_text(encoding="utf-8")))
        self.assertEqual(ids, set(CASES))

    def test_messages_say_what_to_do_instead(self):
        for rule, (path, bads, _) in CASES.items():
            with self.subTest(rule=rule):
                messages = [message for hit, message in findings(path, bads[0]) if hit == rule]
                self.assertTrue(messages)
                for message in messages:
                    self.assertRegex(message, r"(?:^|[.] )(Move|Return|Put|Take|Pass|Call|Import) ")


if __name__ == "__main__":
    unittest.main()
