import sys
from pathlib import Path

# Ajouter le répertoire parent à sys.path pour pouvoir importer app
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.streaming_engine import AdaptiveAutoMLEngine
from app.config import MIN_MODEL_EVALS_BEFORE_SWITCH, MIN_SAMPLES_BEFORE_SWITCH


def main():
    eng = AdaptiveAutoMLEngine()
    eng.current_model_name = next(iter(eng.models))
    eng.metrics.current_model_name = eng.current_model_name
    eng.instance_count = MIN_SAMPLES_BEFORE_SWITCH
    eng.metrics.model_switches = 0
    eng.cooldown_remaining = 0

    candidate = next(
        model_name
        for model_name in eng.models
        if model_name != eng.current_model_name
    )

    for _ in range(MIN_MODEL_EVALS_BEFORE_SWITCH):
        eng.metrics.update_model_result(eng.current_model_name, 0)
        for model_name in eng.models:
            if model_name != eng.current_model_name:
                eng.metrics.update_model_result(model_name, 1)

    for model_name in eng.models:
        eng.bandit.counts[model_name] = MIN_MODEL_EVALS_BEFORE_SWITCH
        eng.bandit.values[model_name] = 0.1

    eng.bandit.values[candidate] = 0.9
    eng.bandit.total_counts = MIN_MODEL_EVALS_BEFORE_SWITCH * len(eng.models)
    eng.bandit.select_arm = lambda: candidate

    print('current_model', eng.current_model_name)
    selected_model = eng._select_model_with_bandit()
    print('selected_model:', selected_model)
    print('switch_allowed:', eng.last_switch_allowed)
    print('model_switches after:', eng.metrics.model_switches)


if __name__ == '__main__':
    main()
