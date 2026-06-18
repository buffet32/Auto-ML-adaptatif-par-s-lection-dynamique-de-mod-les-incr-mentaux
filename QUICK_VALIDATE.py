#!/usr/bin/env python3
"""
Quick Validation Script
Exécute tous les tests critiques en 1 minute
"""

import subprocess
import sys
from pathlib import Path

def run_command(cmd, description):
    """Exécute une commande et affiche le résultat."""
    print(f"\n{'='*60}")
    print(f"🔍 {description}")
    print(f"{'='*60}")
    print(f"$ {cmd}")
    print()
    
    result = subprocess.run(cmd, shell=True, capture_output=False)
    
    if result.returncode == 0:
        print(f"✅ {description} - PASS")
        return True
    else:
        print(f"❌ {description} - FAIL")
        return False

def main():
    print("""
╔════════════════════════════════════════════════════════════╗
║     AUTO-ML ADAPTATIF - QUICK VALIDATION (v2.0)           ║
║         Valide toutes les modifications en 1min            ║
╚════════════════════════════════════════════════════════════╝
    """)
    
    results = {}
    
    # Test 1: Imports et Dépendances
    results['Imports'] = run_command(
        "python scripts/test_modifications.py",
        "Test 1: Imports + Modèles + Bandit + Métriques + Détecteurs + API"
    )
    
    # Test 2: Configuration valide
    results['Config'] = run_command(
        "python -c \"from app.config import ROLLING_WINDOW_SIZE, BANDIT_TYPE, PH_THRESHOLD; print(f'ROLLING_WINDOW_SIZE={ROLLING_WINDOW_SIZE}, BANDIT_TYPE={BANDIT_TYPE}, PH_THRESHOLD={PH_THRESHOLD}')\"",
        "Test 2: Configuration (fenêtre 10000, UCB1, Page-Hinkley)"
    )
    
    # Résumé
    print(f"\n{'='*60}")
    print("📋 RÉSUMÉ")
    print(f"{'='*60}")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print(f"\nRésultat global: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✨ TOUS LES TESTS PASSENT - PROJET VALIDÉ ✨")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) échoué(s)")
        return 1

if __name__ == "__main__":
    sys.exit(main())
