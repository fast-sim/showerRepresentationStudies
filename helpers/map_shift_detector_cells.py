#!/usr/bin/env python3
"""
Map xyzE points through real DD4hep geometry to the detector. 
Shift can be applied to the points before mapping.

Requires a sourced Key4hep environment with PyROOT, DD4hep/DDRec, numpy, h5py.
Input/output positions and --shift-mm are in mm.
Run separately for each shift. See --help. 
NOTICE THAT Output is NOT an EDM4hep simulation or a newly simulated shower.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import h5py
import numpy as np

CPP = r'''
#include "DDRec/CellIDPositionConverter.h"
#include "DD4hep/Volumes.h"
#include "DD4hep/DetElement.h"
#include "DD4hep/Readout.h"
#include "TGeoManager.h"
#include <string>
struct S2PCellQuery {
  bool valid = false;
  unsigned long long id = 0;
  std::string readout;
  double x = 0, y = 0, z = 0;
};
S2PCellQuery s2pQuery(const dd4hep::Detector& det,
                     const dd4hep::rec::CellIDPositionConverter& conv,
                     double x, double y, double z) {
  S2PCellQuery out;
  auto* gm = det.world().volume()->GetGeoManager();
  auto* node = gm->FindNode(x, y, z);
  if (!node) return out;
  dd4hep::PlacedVolume pv(node);
  if (!pv.isValid() || !pv.volume().isSensitive()) return out;
  dd4hep::SensitiveDetector sd = pv.volume().sensitiveDetector();
  if (!sd.isValid()) return out;
  dd4hep::Readout ro = sd.readout();
  if (!ro.isValid()) return out;
  out.id = conv.cellID(dd4hep::Position(x,y,z));
  if (!conv.findContext(out.id)) return out;
  auto center = conv.position(out.id);
  out.readout = ro.name();
  out.x = center.x(); out.y = center.y(); out.z = center.z();
  out.valid = true;
  return out;
}
'''

def read_incident_primaries(original_h5):
    """Select the configured (0,Y,0) vertex from an original Y...mm file."""
    match = re.search(r"Y([+-]?\d+(?:\.\d+)?)mm", Path(original_h5).name)
    if match is None:
        raise ValueError(f'Original filename lacks Y...mm: {original_h5}')
    expected = np.array([0., float(match.group(1)), 0.])
    with h5py.File(original_h5, 'r') as f:
        p = f['primary']
        events, vertices = p['event_id'][:], p['vertex'][:]
        momenta, pdgs = p['momentum'][:], p['pdg'][:]
    matches = np.all(np.isclose(vertices, expected, atol=1e-3, rtol=0), axis=1)
    incident = {}
    for event in np.unique(events):
        indices = np.flatnonzero((events == event) & matches)
        if len(indices) != 1:
            raise ValueError(f'Event {event}: {len(indices)} primary records match {expected.tolist()}')
        i = indices[0]
        momentum = momenta[i].astype(float)
        norm = np.linalg.norm(momentum)
        if not np.all(np.isfinite(momentum)) or norm == 0:
            raise ValueError(f'Event {event}: invalid momentum')
        incident[int(event)] = dict(vertex_mm=vertices[i].astype(float),
                                   momentum=momentum, direction=momentum/norm, pdg=int(pdgs[i]))
    return incident


class GeometryMapper:
    def __init__(self, compact):
        import ROOT
        import dd4hep
        if ROOT.gSystem.Load('libDDRec') < 0:
            raise RuntimeError('Cannot load libDDRec; source Key4hep first.')
        if not ROOT.gInterpreter.Declare(CPP):
            raise RuntimeError('Cannot compile DD4hep query adapter.')
        self.root = ROOT
        self.det = dd4hep.Detector.getInstance()
        self.det.fromXML(str(Path(compact).resolve()))
        # fromXML initializes the volume manager for these compact files.
        # CellIDPositionConverter retrieves it through getVolumeManager().
        # Do not re-run the plugin through the version-dependent apply binding.
        self.converter = ROOT.dd4hep.rec.CellIDPositionConverter(self.det)
        self.mm = float(dd4hep.mm)

    def map(self, positions):
        n = len(positions)
        ids = np.zeros(n, dtype=np.uint64)
        valid = np.zeros(n, dtype=bool)
        centers = np.full((n, 3), np.nan)
        names = np.full(n, '', dtype=object)
        # Query all points, including repeated positions; no nearest-cell fallback.
        for i, xyz in enumerate(positions):
            if not np.all(np.isfinite(xyz)):
                continue
            q = self.root.s2pQuery(self.det, self.converter, *map(float, xyz * self.mm))
            if q.valid:
                ids[i], valid[i], names[i] = int(q.id), True, str(q.readout)
                centers[i] = np.array([q.x, q.y, q.z]) / self.mm
            if (i + 1) % 100000 == 0:
                print(f'  mapped {i + 1}/{n}', flush=True)
        return ids, valid, centers, names


def cell_sums(events, energy, ids, valid, names):
    """Aggregate by event AND readout AND cell; cell IDs alone are not assumed unique."""
    keys = np.empty(np.count_nonzero(valid), dtype=[('event', '<i8'), ('readout', '<i4'), ('cell', '<u8')])
    readouts, ri = np.unique(names[valid].astype(str), return_inverse=True)
    keys['event'], keys['readout'], keys['cell'] = events[valid], ri, ids[valid]
    unique, inverse = np.unique(keys, return_inverse=True)
    sums = np.bincount(inverse, weights=energy[valid], minlength=len(unique))
    return unique, sums, readouts


def write_mapping(group, events, energy, mapping):
    ids, valid, centers, names = mapping
    group.create_dataset('cell_id', data=ids)
    group.create_dataset('valid', data=valid)
    group.create_dataset('cell_center_mm', data=centers)
    group.create_dataset('readout', data=names.astype(object), dtype=h5py.string_dtype())
    keys, sums, readouts = cell_sums(events, energy, ids, valid, names)
    cells = group.create_group('cells')
    for key in ('event', 'readout', 'cell'):
        cells.create_dataset(key, data=keys[key])
    cells.create_dataset('energy', data=sums)
    cells.create_dataset('readout_names', data=readouts.astype(object), dtype=h5py.string_dtype())


def run(args, mapper=None):
    source, target = Path(args.input).resolve(), Path(args.output).resolve()
    if source == target or target.exists():
        raise ValueError('Output must be a new path distinct from input.')
    original = getattr(args, 'original_h5', None)
    incident = read_incident_primaries(original) if original else None
    delta = np.asarray(args.shift_mm, dtype=float)
    if not np.all(np.isfinite(delta)):
        raise ValueError('Shift must be finite.')
    with h5py.File(source, 'r') as f:
        s = f['steps']
        position = np.asarray(s['position'], dtype=float)
        energy = np.asarray(s['energy'], dtype=float)
        events = np.asarray(s['event_id'], dtype=np.int64)
        if position.shape != (len(energy), 3) or events.shape != energy.shape:
            raise ValueError('Expected steps/position (N,3), energy (N,), event_id (N,).')
        if not np.all(np.isfinite(energy)) or np.any(energy < 0):
            raise ValueError('Energy must be finite and nonnegative.')
        if incident is not None:
            missing = set(map(int, np.unique(events))) - set(incident)
            if missing:
                raise ValueError(f'Events missing from original primary: {sorted(missing)[:10]}')
        mapper = mapper or GeometryMapper(args.compact_xml)
        print('Mapping original points...', flush=True)
        before = mapper.map(position)
        print('Mapping shifted points...', flush=True)
        shifted = position + delta
        after = mapper.map(shifted) if np.any(delta) else before
        both = before[1] & after[1]
        changed = both & ((before[0] != after[0]) | (before[3] != after[3]))
        # Every source point is retained, including unmapped points.
        target.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(target, 'x') as out:
            for key in f:
                f.copy(key, out)
            for key, value in f.attrs.items():
                out.attrs[key] = value
            out.attrs['artifact_role'] = 'geometry_shift_validation'
            out.attrs['shift_mm'] = delta
            out.attrs['compact_xml'] = str(Path(args.compact_xml).resolve())
            out.attrs['source_file'] = str(source)
            out.attrs['unmapped_cell_id_requires_valid_mask'] = True
            steps = out['steps']
            for name, data in [('position', shifted), ('cell_id', after[0])]:
                if name in steps:
                    del steps[name]
                steps.create_dataset(name, data=data)
            if 'cell_mapping_valid' in steps:
                del steps['cell_mapping_valid']
            steps.create_dataset('cell_mapping_valid', data=after[1])
            # Keep all original collection/particle metadata for provenance; mapped
            # readout names are authoritative in geometry_shift/after/readout.
            if 'geometry_shift' in out:
                del out['geometry_shift']
            g = out.create_group('geometry_shift')
            if incident is not None:
                out.attrs['incident_original_h5'] = str(Path(original).resolve())
                out.attrs['incident_selection_rule'] = 'filename_Ymm_matches_vertex_0_Y_0'
                ip = g.create_group('incident')
                ids = np.unique(events)
                ip.create_dataset('event_id', data=ids)
                for field in ('vertex_mm', 'momentum', 'direction', 'pdg'):
                    ip.create_dataset(field, data=np.asarray([incident[int(e)][field] for e in ids]))
                ip.attrs['role'] = 'source_conditions_only; automatic_geometry_shift_not_applied'

            if 'cell_id' in s:
                g.create_dataset('source_cell_id', data=s['cell_id'][:])
            g.create_dataset('source_position_mm', data=position)
            write_mapping(g.create_group('before'), events, energy, before)
            write_mapping(g.create_group('after'), events, energy, after)
            g.create_dataset('cell_changed', data=changed)
            g.create_dataset('point_shift_distance_mm', data=np.linalg.norm(shifted-position, axis=1))
            dist = np.full(len(events), np.nan)
            dist[both] = np.linalg.norm(after[2][both]-before[2][both], axis=1)
            g.create_dataset('cell_center_shift_distance_mm', data=dist)
            summary = g.create_group('per_event')
            eids, inverse = np.unique(events, return_inverse=True)
            summary.create_dataset('event_id', data=eids)
            for name, weights in [('energy_total', energy),
                                  ('energy_unmapped_before', energy * ~before[1]),
                                  ('energy_unmapped_after', energy * ~after[1]),
                                  ('energy_changed_cell', energy * changed),
                                  ('points_total', np.ones(len(events))),
                                  ('points_unmapped_after', (~after[1]).astype(int))]:
                summary.create_dataset(name, data=np.bincount(inverse, weights=weights, minlength=len(eids)))
            if 'cell_id' in s:
                mismatch = before[1] & (s['cell_id'][:] != before[0])
                g.create_dataset('source_cell_id_mismatch', data=mismatch)
                g.attrs['source_cell_id_mismatch_count'] = int(mismatch.sum())
    result = dict(points=len(events), mapped_before=int(before[1].sum()),
                  mapped_after=int(after[1].sum()), changed_cell=int(changed.sum()),
                  total_energy=float(energy.sum()),
                  unmapped_energy_before=float(energy[~before[1]].sum()),
                  unmapped_energy_after=float(energy[~after[1]].sum()),
                  shift_mm=delta.tolist(), output=str(target))
    print(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True, help='New validation HDF5; refuses overwrite.')
    p.add_argument('--original-h5', help='Original Y...mm HDF5 used to resolve incident primary per event')
    p.add_argument('--compact-xml', required=True, help='Full matching DD4hep compact XML.')
    p.add_argument('--shift-mm', type=float, nargs=3, default=[0, 0, 0], metavar=('DX', 'DY', 'DZ'),
                   help='One global rigid translation in mm; default maps without shifting.')
    run(p.parse_args())

if __name__ == '__main__':
    main()
