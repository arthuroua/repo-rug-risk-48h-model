import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper


OUT_DIR = Path(__file__).resolve().parent
MODEL_PATH = OUT_DIR / "model.onnx"
CONFIG_PATH = OUT_DIR / "config.json"
SAMPLE_INPUT_PATH = OUT_DIR / "sample_input.json"
SAMPLE_OUTPUT_PATH = OUT_DIR / "sample_output.json"
README_PATH = OUT_DIR / "README.md"


# Feature order:
# 1 days_since_last_commit
# 2 commit_velocity_7d
# 3 new_contributors_30d
# 4 issue_burst_ratio
# 5 stars_growth_7d
# 6 license_missing
# 7 readme_risk_flags
# 8 suspicious_install_patterns
# 9 dependency_churn_14d
# 10 security_policy_exists
W = np.array(
    [
        [0.018],   # more days since commit -> higher risk
        [-0.020],  # higher commit velocity -> lower risk
        [-0.010],  # more contributors -> lower risk
        [1.400],   # issue burst -> higher risk
        [-0.035],  # stars growth -> lower risk
        [1.000],   # missing license -> higher risk
        [0.900],   # risky readme flags -> higher risk
        [1.250],   # suspicious install patterns -> higher risk
        [2.000],   # dependency churn -> higher risk
        [-0.700],  # has security policy -> lower risk
    ],
    dtype=np.float32,
)
B = np.array([-0.800], dtype=np.float32)


def build_onnx_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 10])
    risk_score = helper.make_tensor_value_info("risk_score", TensorProto.FLOAT, [None, 1])
    risk_class_id = helper.make_tensor_value_info("risk_class_id", TensorProto.INT64, [None, 1])

    w_init = numpy_helper.from_array(W, name="W")
    b_init = numpy_helper.from_array(B, name="B")

    t025 = numpy_helper.from_array(np.array([0.25], dtype=np.float32), name="T025")
    t050 = numpy_helper.from_array(np.array([0.50], dtype=np.float32), name="T050")
    t075 = numpy_helper.from_array(np.array([0.75], dtype=np.float32), name="T075")

    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["z1"], name="MatMul_X_W"),
        helper.make_node("Add", ["z1", "B"], ["logit"], name="Add_Bias"),
        helper.make_node("Sigmoid", ["logit"], ["risk_score"], name="Sigmoid_RiskScore"),
        helper.make_node("GreaterOrEqual", ["risk_score", "T025"], ["g025"], name="GE_025"),
        helper.make_node("GreaterOrEqual", ["risk_score", "T050"], ["g050"], name="GE_050"),
        helper.make_node("GreaterOrEqual", ["risk_score", "T075"], ["g075"], name="GE_075"),
        helper.make_node("Cast", ["g025"], ["c025"], name="Cast025", to=TensorProto.INT64),
        helper.make_node("Cast", ["g050"], ["c050"], name="Cast050", to=TensorProto.INT64),
        helper.make_node("Cast", ["g075"], ["c075"], name="Cast075", to=TensorProto.INT64),
        helper.make_node("Add", ["c025", "c050"], ["class_tmp"], name="AddClass1"),
        helper.make_node("Add", ["class_tmp", "c075"], ["risk_class_id"], name="AddClass2"),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="RepoRugRisk48hGraph",
        inputs=[x],
        outputs=[risk_score, risk_class_id],
        initializer=[w_init, b_init, t025, t050, t075],
    )
    model = helper.make_model(
        graph,
        producer_name="arthur-repo-rug-risk-48h",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 8
    checker.check_model(model)
    return model


def classify(score: float) -> str:
    if score >= 0.75:
        return "critical"
    if score >= 0.50:
        return "high"
    if score >= 0.25:
        return "medium"
    return "low"


def main() -> None:
    model = build_onnx_model()
    onnx.save(model, MODEL_PATH)

    sample_x = np.array([[3, 42, 5, 0.2, 18, 0, 1, 0, 0.12, 1]], dtype=np.float32)
    logit = float(sample_x @ W + B)
    score = float(1.0 / (1.0 + np.exp(-logit)))
    class_id = int((score >= 0.25) + (score >= 0.50) + (score >= 0.75))

    config = {
        "model_name": "arthur-repo-rug-risk-48h",
        "version": "1.00",
        "input_tensor": "X",
        "output_tensors": ["risk_score", "risk_class_id"],
        "task": "Risk Models",
        "risk_class_mapping": {
            "0": "low",
            "1": "medium",
            "2": "high",
            "3": "critical",
        },
        "features": [
            "days_since_last_commit",
            "commit_velocity_7d",
            "new_contributors_30d",
            "issue_burst_ratio",
            "stars_growth_7d",
            "license_missing",
            "readme_risk_flags",
            "suspicious_install_patterns",
            "dependency_churn_14d",
            "security_policy_exists",
        ],
    }
    sample_input = {"X": sample_x.tolist()}
    sample_output = {
        "risk_score": [round(score, 6)],
        "risk_class_id": [class_id],
        "risk_class": [classify(score)],
    }

    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
    SAMPLE_INPUT_PATH.write_text(json.dumps(sample_input, indent=2), encoding="utf-8")
    SAMPLE_OUTPUT_PATH.write_text(json.dumps(sample_output, indent=2), encoding="utf-8")

    README_PATH.write_text(
        """# arthur-repo-rug-risk-48h

Short-horizon risk model for GitHub/Web3 repositories.

## Outputs
- `risk_score` in range [0, 1]
- `risk_class_id`:
  - `0` low
  - `1` medium
  - `2` high
  - `3` critical

## Input features
1. days_since_last_commit
2. commit_velocity_7d
3. new_contributors_30d
4. issue_burst_ratio
5. stars_growth_7d
6. license_missing
7. readme_risk_flags
8. suspicious_install_patterns
9. dependency_churn_14d
10. security_policy_exists

## Notes
This model is designed as an early-warning signal and should be combined with manual review.
""",
        encoding="utf-8",
    )

    print(f"Created: {MODEL_PATH}")
    print(f"Created: {CONFIG_PATH}")
    print(f"Created: {SAMPLE_INPUT_PATH}")
    print(f"Created: {SAMPLE_OUTPUT_PATH}")
    print(f"Created: {README_PATH}")


if __name__ == "__main__":
    main()
