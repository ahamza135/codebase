"""Task8 read-only saved-field replay. No fitting, archived writes or campaigns."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from thesis_AHS.response_contract import BOUNDED, STRICT, VERSION, classify_field, validate_result, content_hash
from thesis_AHS.response_pairing import NAMESPACE, paired_responses
from thesis_AHS.realizations_v2 import RealizedFold
from thesis_AHS.parameter_registry import GEOMETRY_PARAMETERS
from thesis_AHS.metrics import quality_match_percent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def replay(reports, output):
    reports,output=Path(reports),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    task7=reports/"Task7"; diagnostics=reports/"Task6/diagnostics"
    prior=read(task7/"replay/field_replay.json")
    results={}; sources={}; inputs={}; storage=[]; quality10=0; quality20=[]; strict_count=0; missing=0
    for r in prior:
        cid=r["case_id"]; cp=diagnostics/"cases"/(cid+".json"); ap=Path(r["source_array"])
        if not cp.is_file() or not ap.is_file():
            raise FileNotFoundError(f"Required saved evidence: {cp}, {ap}")
        assert sha(cp)==r["source_json_sha256"] and sha(ap)==r["source_array_sha256"], cid
        source=read(cp);c=source["configuration"];sources[cid]=source
        g=RealizedFold(**{k:source["geometry"][k] for k in GEOMETRY_PARAMETERS},**c["geometry"]["settings"],
            domain=c["geometry"]["domain"],fold_phase_fraction=source["realization"]["fold_phase_fraction"])
        with np.load(ap,allow_pickle=False) as a, np.load(task7/"replay/columns"/(cid+".npz"),allow_pickle=False) as old:
            axes=[a[k] for k in ("x","y","z")];truth=g.interfaces(*np.meshgrid(*axes[:2],indexing="ij"))
            result,evidence=classify_field(a["scalar_field"],axes,truth,version=VERSION,model_lithology=a["lithology"])
            validate_result(result)
            assert result["field_status"]=="finite_valid_field"
            for key in BOUNDED:
                assert result["responses"][key]==r[key], (cid,key)
            for label in ("lower","upper"):
                for key in ("selected_"+label,"true_"+label,label+"_valid",label+"_within_tolerance"):
                    np.testing.assert_array_equal(evidence[key],old[key])
                counts=result["horizons"][label]; valid=evidence[label+"_valid"]
                assert counts["required_columns"]==valid.size==r[label+"_required_columns"]
                assert counts["selected_crossing_count"]==int(valid.sum())==r[label+"_selected_crossing_count"]
                assert counts["within_tolerance_count"]==int(evidence[label+"_within_tolerance"].sum())==r[label+"_within_tolerance_count"]
                assert counts["multiple_root_columns"]==r[label+"_multiple_root_columns"]
                missing+=counts["missing_crossing_count"]
            assert result["diagnostics"]["selected_lower_ge_upper_columns"]==r["selected_lower_ge_upper_columns"]
            missing_xy = ~(evidence['lower_valid'] & evidence['upper_valid'])
            np.testing.assert_array_equal(evidence['missing_profile_xy_indices'],np.argwhere(missing_xy))
            np.testing.assert_array_equal(evidence['missing_column_scalar_profiles'],a['scalar_field'][missing_xy])
            if result["strict_metrics"] is not None:
                strict_count+=1
                for key in STRICT:
                    assert result["strict_metrics"][key]==r["strict_metrics"][key], (cid,key)
                for key in ("rmse_lower","rmse_upper","mae_lower","mae_upper","mean_rmse","mean_mae"):
                    np.testing.assert_allclose(result["strict_metrics"][key],source["metrics"][key],atol=0,rtol=1e-13)
                for label in ("lower","upper"):
                    archival_q=quality_match_percent(truth[0 if label=="lower" else 1],evidence["selected_"+label],c["evaluation"]["interface_tolerance"])
                    np.testing.assert_allclose(archival_q,source["metrics"]["quality_"+label+"_percent"],atol=1e-12,rtol=0)
                if c["evaluation"]["interface_tolerance"]==10.:
                    quality10+=1
                    np.testing.assert_allclose(result["responses"]["within_tolerance_mean_percent"],source["metrics"]["quality_mean_percent"],atol=1e-12,rtol=0)
                else:
                    assert c["evaluation"]["interface_tolerance"]==20.
                    quality20.append({"case_id":cid,"archival_tolerance":20.,"archival_quality":source["metrics"]["quality_mean_percent"],
                                      "new_tolerance":10.,"new_coverage":result["responses"]["within_tolerance_mean_percent"]})
            observation_array_hash=hashlib.sha256(a['observation_xy'].tobytes()+a['observation_z'].tobytes()).hexdigest()
            assert observation_array_hash==r['observation_array_sha256']
            buffer=BytesIO();np.savez_compressed(buffer,**evidence)
            storage.append({"case_id":cid,"scalar_field_raw_bytes":a['scalar_field'].nbytes,
                            "compact_evidence_compressed_bytes":len(buffer.getvalue()),
                            "result_json_bytes":len(json.dumps(result,allow_nan=False).encode())})
        inputs[cid]={"case_json":str(cp),"case_sha256":sha(cp),"array":str(ap),"array_sha256":sha(ap),
                     "old_columns":str(task7/'replay/columns'/(cid+'.npz')),"old_columns_sha256":sha(task7/'replay/columns'/(cid+'.npz')),
                     "observation_sha256":source['observation_sha256'],"observation_array_sha256":observation_array_hash,
                     "observation_identity_limit":"Full metadata hash inherited from Task6/7 verified record; archived XY/Z alone cannot reconstruct it",
                     "archival_tolerance":c['evaluation']['interface_tolerance']}
        results[cid]=result
    prior_pairs=read(task7/'replay/paired_replay.json');pairs=[]
    for old in prior_pairs:
        cid,rid=old['candidate_id'],old['reference_id'];c,r=sources[cid],sources[rid]
        for key in ('geometry','realization'):assert c[key]==r[key]
        assert inputs[cid]['observation_sha256']==inputs[rid]['observation_sha256']
        assert inputs[cid]['observation_array_sha256']==inputs[rid]['observation_array_sha256']
        assert c['configuration']['grid']==r['configuration']['grid']
        assert c['settings']['method']==r['settings']['method'] and c['settings']['conditions']==r['settings']['conditions']
        # Replay bindings deliberately cannot be native cache records: these are
        # historical fields, not fits produced by the new source manifest.
        binding={"namespace":NAMESPACE,"response_version":VERSION,"replay_only":True,
                 "historical_reference_key":old['reference_key'],"observations_sha256":inputs[rid]['observation_sha256'],
                 "observation_array_sha256":inputs[rid]['observation_array_sha256'],"geometry":r['geometry'],
                 "realization":r['realization'],"grid":r['configuration']['grid'],"tolerance":10.,
                 "reference_settings":r['settings'],"reference_native_settings":r['native'],
                 "reference_source_array_sha256":inputs[rid]['array_sha256']}
        pair=paired_responses(results[cid],results[rid],candidate_binding=binding,reference_binding_record=binding)
        assert pair['paired_available']
        for key in BOUNDED[:-1]:assert pair['responses']['difference_'+key]==old['differences'][key]
        for key in ('relative_rmse','relative_mae','log_relative_rmse','log_relative_mae'):
            assert pair['responses'][key]==(old['relative'][key] if old['relative'] else None)
        # Margin records already stored once in fields.json; retain explicit IDs.
        pair.pop('candidate');pair.pop('reference')
        pair.update(candidate_id=cid,reference_id=rid,historical_reference_key=old['reference_key'],
                    historical_outcome=old['original_outcome'],replay_only=True)
        pairs.append(pair)
    assert (len(results),strict_count,len(results)-strict_count,missing,len(pairs),quality10,len(quality20))==(114,78,36,45122,68,76,2)
    assert set(results)=={r['case_id'] for r in prior}
    summary={"response_version":VERSION,"field_replays":len(results),"strict_complete":strict_count,
        "incomplete":len(results)-strict_count,"missing_interface_columns":missing,"pair_identities":len(pairs),
        "unique_historical_references":len({p['historical_reference_key'] for p in pairs}),
        "panel_outcomes":dict(Counter(p['historical_outcome'] for p in pairs[:42])),
        "quality_matches_at10":quality10,"separate_tolerance20_records":quality20,"new_fits":0,
        "production_authorized":False,"scientific_ready_for_production":False,"all_masks_array_exact":True,
        "all_114_field_ids_exact":True,"all_68_pair_ids_exact":True,
        "source_identity_note":"Historical fields remain bound to their archived source records. New evaluator did not produce historical fits.",
        "storage":storage}
    write(output/'fields.json',results);write(output/'pairs.json',pairs);write(output/'source_bindings.json',inputs)
    write(output/'summary.json',summary)
    print({k:v for k,v in summary.items() if not isinstance(v,(dict,list))})
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(argv)
    with patch('thesis_AHS.interpolation_v2.run_interpolation_v2',side_effect=AssertionError('Task8 replay forbids fits')) as guard:
        replay(args.reports,args.output);assert guard.call_count==0


if __name__=='__main__':main()
