"""Measured wedge CSV adapter. No instrument data are assumed or fabricated.

Usage: cpqpd-analyze --config instrument.json
       --input measured.csv --output reconstructed.csv
CSV columns: V_vert,V_lat,direction; optional N_guess_N,mu_guess.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from cpqpd.cp_qpd import Geometry, Optics
from cpqpd.refined import Refinement
from cpqpd.cantilever import constrained_inverse


def analyze(config_path, input_path, output_path):
    config_path=Path(config_path)
    cfg=json.loads(config_path.read_text())
    required=['geometry','optics','tip_height_m','laser_x','laser_y','wedge_angle_deg',
              'voltage_offset_V','normalized_signal_per_volt','signal_noise_std']
    missing=[key for key in required if key not in cfg]
    if missing:raise ValueError('Missing measured calibration fields: '+', '.join(missing))
    g=Geometry(**cfg['geometry']);op=Optics(**cfg['optics'])
    # A measured 2x2 electronics/gain map permits known electronic mixing.
    matrix=np.asarray(cfg['normalized_signal_per_volt'],float)
    offset=np.asarray(cfg['voltage_offset_V'],float)
    if matrix.shape!=(2,2) or offset.shape!=(2,) or not np.isfinite(matrix).all() or np.linalg.cond(matrix)>1e6:
        raise ValueError('A calibrated nonsingular 2x2 voltage map and two offsets are required')
    if cfg.get('moment_convention','cross_product')!='cross_product':
        raise ValueError('Only right-handed cross-product moments are supported')
    rcfg=dict(cfg.get('refinement',{}));rcfg['tip_height']=cfg['tip_height_m']
    if rcfg.get('compliance'):
        rcfg['compliance']=str((config_path.parent/rcfg['compliance']).resolve())
    ref=Refinement(**rcfg)
    data=list(csv.DictReader(Path(input_path).open()))
    if not data:raise ValueError('Input has no measured observations')
    rows=[]
    previous_initial=None
    for i,row in enumerate(data):
        output=dict(row,row_index=i)
        try:
            measured=np.array([float(row['V_vert']),float(row['V_lat'])])
            direction=int(row['direction'])
            if direction not in [-1,1]:raise ValueError('direction must be +/-1')
            signal=matrix@(measured-offset)
            if not np.isfinite(signal).all() or np.any(abs(signal/op.gain)>=.98):
                raise ValueError('Invalid or saturated measured signal; force inversion withheld')
            angle=float(row.get('wedge_angle_deg') or cfg['wedge_angle_deg'])
            initial=previous_initial if cfg.get('warm_start',False) and previous_initial is not None else (float(row.get('N_guess_N') or 1e-7)/1e-7,float(row.get('mu_guess') or .2))
            fit=constrained_inverse(signal,g,op,x=cfg['laser_x'],y=cfg['laser_y'],tip_height=cfg['tip_height_m'],
                                     thermal_preload=cfg.get('thermal_preload_N',0.),constraint='wedge',
                                     wedge_angle_deg=angle,direction=direction,
                                     initial=initial,
                                     sigma=cfg['signal_noise_std'],boundary_mode='cantilever_refined',refinement=ref)
            if not fit['success'] or fit['at_bounds'] or fit['saturation_warning']:
                raise ValueError('Local inverse is ill-conditioned, saturated or hits its prior bound')
            previous_initial=fit['parameters']
            th=np.deg2rad(angle)
            output.update(status='reconstructed',FN_N=fit['fn'],FT_N=fit['ft'],mu=fit['parameters'][1],
                          normal_reaction_N=fit['parameters'][0]*1e-7,
                          signed_friction_N=-(fit['ft']*np.cos(th)+fit['fn']*np.sin(th)),
                          condition=fit['condition'],residual_norm=fit['residual_norm'],
                          captured_power=fit['captured_power_fraction'],singular_min=fit['force_singular_min'],
                          clipping_warning=fit['aperture_warning'],message='')
        except (ValueError,RuntimeError,KeyError) as exc:
            output.update(status='rejected',message=str(exc))
        rows.append(output)
    keys=list(dict.fromkeys(key for row in rows for key in row))
    path=Path(output_path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,keys);writer.writeheader();writer.writerows(rows)
    metadata=dict(input_file=str(Path(input_path).resolve()),config_file=str(config_path.resolve()),
                  number_of_rows=len(rows),accepted=sum(r['status']=='reconstructed' for r in rows),
                  rejected=sum(r['status']=='rejected' for r in rows),
                  status='user_supplied_data_processing_not_automatic_validation',
                  assumptions='fixed laboratory beam, known wedge geometry and calibrated two-channel voltage map',
                  uncertainty='signal-noise covariance only; material/geometry/contact/model error is not included')
    path.with_suffix('.metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();rows=analyze(args.config,args.input,args.output)
    print(f'Processed {len(rows)} supplied rows: {sum(r["status"]=="reconstructed" for r in rows)} accepted.')


if __name__=='__main__':main()
