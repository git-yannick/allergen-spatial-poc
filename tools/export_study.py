"""Export completed study trials and all sample records from raw trial snapshots."""
import argparse
import json
from src.experiment import export_study


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,help='Study root, participant or session directory')
    parser.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    print(json.dumps(export_study(args.input,args.output),indent=2))


if __name__=='__main__':main()
