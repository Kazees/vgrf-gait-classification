"""Baixa a base GaitNDD (PhysioNet) para as pastas usadas pelos notebooks.

Base: Gait in Neurodegenerative Disease Database (identificador "gaitndd", v1.0.0)
https://physionet.org/content/gaitndd/1.0.0/
Licença: Open Data Commons Attribution License v1.0 (ODC-By 1.0)

O que é baixado:
  data/  registros WFDB (.hea, .let, .rit) dos 64 sujeitos e subject-description.txt
  ts/    séries de intervalos de passada (.ts), uma por sujeito (usadas só pelos
         notebooks em notebooks/exploratory/df_ts e graficos_ts)

Uso (a partir da raiz do repositório):
    python scripts/download_data.py
    python scripts/download_data.py --skip-ts          # só os sinais VGRF
    python scripts/download_data.py --overwrite        # rebaixa o que já existe

Alternativa manual, sem Python (baixa tudo para uma única pasta):
    wget -r -N -c -np https://physionet.org/files/gaitndd/1.0.0/
Nesse caso, mova os arquivos .hea/.let/.rit e subject-description.txt para data/
e os arquivos .ts para ts/.
"""

import argparse
import sys
from pathlib import Path

import wfdb

DB = "gaitndd"
RAIZ = Path(__file__).resolve().parent.parent
N_REGISTROS_ESPERADOS = 64  # 13 ELA, 16 controle, 20 DH, 15 DP


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=RAIZ / "data", help="destino dos sinais WFDB (padrão: ./data)")
    ap.add_argument("--ts-dir", type=Path, default=RAIZ / "ts", help="destino dos arquivos .ts (padrão: ./ts)")
    ap.add_argument("--skip-ts", action="store_true", help="não baixar os arquivos .ts")
    ap.add_argument("--overwrite", action="store_true", help="sobrescrever arquivos já existentes")
    ap.add_argument("--records", nargs="+", help="baixar só estes registros (ex.: als1 park1); usado para testes")
    args = ap.parse_args()

    registros = args.records or wfdb.get_record_list(DB)
    if not args.records and len(registros) != N_REGISTROS_ESPERADOS:
        sys.exit(f"Esperava {N_REGISTROS_ESPERADOS} registros em '{DB}', encontrei {len(registros)}.")
    print(f"Base '{DB}': {len(registros)} registro(s).")

    args.data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Baixando sinais WFDB para {args.data_dir} ...")
    wfdb.dl_database(DB, str(args.data_dir), records=registros, overwrite=args.overwrite)
    wfdb.dl_files(DB, str(args.data_dir), ["subject-description.txt"], overwrite=args.overwrite)

    if not args.skip_ts:
        args.ts_dir.mkdir(parents=True, exist_ok=True)
        print(f"Baixando séries .ts para {args.ts_dir} ...")
        wfdb.dl_files(DB, str(args.ts_dir), [f"{r}.ts" for r in registros], overwrite=args.overwrite)

    n_hea = len(list(args.data_dir.glob("*.hea")))
    n_ts = len(list(args.ts_dir.glob("*.ts"))) if not args.skip_ts else 0
    print(f"Concluído: {n_hea} cabeçalhos .hea em {args.data_dir}; {n_ts} arquivos .ts em {args.ts_dir}.")


if __name__ == "__main__":
    main()
