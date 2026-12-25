"""Research-only inference using the same optional derived-feature transform as training."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .inference import prepare_patient, score_patient
from .journal_models import ReferenceTCN, clinical_inputs
from .models import TCN
from .representation import TIME_AWARE
from .study import ROOT, sha256


def score_file(content, directory, root=ROOT):
    directory = Path(directory)
    result = json.loads((directory/'result.json').read_text())
    checkpoint = directory/'best.pt'
    if sha256(checkpoint) != result['checkpoint_sha256']:
        raise ValueError('Journal model checkpoint checksum mismatch')
    provenance_path = directory/'provenance.json'
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        metadata = 'data/processed/preprocessing_config.json'
        if sha256(root/metadata) != provenance['dataset_hashes'][metadata]:
            raise ValueError('Journal model preprocessing checksum mismatch')
        if result['model'] == 'clinical' and sha256(directory/'derived_preprocessing.json') != provenance['files']['derived_preprocessing.json']:
            raise ValueError('Journal derived preprocessing checksum mismatch')
    patient = prepare_patient(content, root, representation=TIME_AWARE)
    if result['model'] == 'clinical':
        config = json.loads((root/'data/processed/preprocessing_config.json').read_text())
        stats = json.loads((directory/'derived_preprocessing.json').read_text())
        patient = replace(patient, inputs=clinical_inputs(patient.inputs, config, stats))
        model = TCN(130, **result['config']['model_cfg'])
    elif result['model'] == 'reference':
        model = ReferenceTCN()
    elif result['model'] == 'baseline':
        model = TCN(120, **result['config']['model_cfg'])
    else:
        raise ValueError('Unknown journal model')
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    with torch.inference_mode():
        return score_patient(model, patient, result['threshold'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('patient', type=Path)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    score_file(args.patient.read_bytes(), args.experiment).to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
