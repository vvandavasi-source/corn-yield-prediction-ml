#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FINAL CORN YIELD MODEL — 2022–2025 holdouts, 200 XGBoost trees, seed 42.

Standalone Python. Recursively reads D:/corn_yield/model_inputs, including
lagged cdls_yield_prisms and CSV inputs within ZIP archives.

ONE training protocol: historical SAME-YEAR final CDL observations only.
ONE fitted model per evaluation year/checkpoint (56 fits with default years
and all 14 DOYs from 65 to 273). Training years always precede the evaluation year.

Testing scenarios, on identical counties using the SAME fitted model:
  PREVIOUS_CDL: previous-year CDL control.
  FINAL_CDL: final same-year CDL hindsight benchmark.
  CLEAN_REBUILT: our ICDL (required in each default holdout year).
  STUDY: published ICDL (required in each selected holdout year).
Through DOY 177, only previous-year CDL and final CDL are evaluated.
ICDL comparisons begin at DOY 193 under the existing availability schedule.
Previous-CDL exports are required only for evaluation years. Historical
same-year CDL exports, including those before 2022, supply model training.

Canonical monthly filenames:
  Corn_MODIS_YYYY_CLEAN_REBUILT_JUNE/JULY/AUGUST.csv
  Corn_MODIS_YYYY_STUDY_JUNE/JULY/AUGUST.csv
Annual history: Corn_MODIS_same_year_YYYY.csv (or YYYY_FINAL_CDL).
Control: Corn_MODIS_YYYY_PREVIOUS_CDL.csv.
Identical download copies are accepted; conflicting versions stop the run.

Features and causal yield-trend, vegetation-anomaly, interpolation and
training-only median protocols retain V5 behavior. PRISM is retrospective.
June/July/August masks are allowed from July/August/September 1 or later
declared availability. Export metadata does not prove historical release
dates or mask-label provenance. Missing metadata is reported explicitly.

New unique work/results folders are created by default on each invocation.
Use --output-dir explicitly to inspect/replot a previous run.
icdl_vs_previous_cdl_control.csv reports each ICDL's paired improvement.
summary_by_scenario.csv averages available year/checkpoint cells. Use paired
tables to compare scenarios on the same years and checkpoints.

Dependencies: numpy pandas>=2 matplotlib scikit-learn xgboost.
--check-inputs-only checks required files/MODIS metadata without fitting;
it does not validate yields, weather or soils.
Successful full-season runs also build the dossier PDF and PNGs when the
figure script and its reference ZIP are next to this file. Use --no-dossier
to skip this step.
"""

import argparse
import errno
import io
import tempfile
import uuid
import sys
import os
import hashlib
import json
import zipfile
import shutil
import subprocess
import warnings
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
try:
    from IPython.display import display
except Exception:

    def display(obj):
        print(obj)
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)
pd.set_option('display.max_columns', 250)
pd.set_option('display.width', 240)
MODEL_VERSION = 'CY2_FINAL_SAME_YEAR_TRAIN_200_TREES_2022_2025_DOY65'
HOLDOUT_YEARS = tuple(range(2022, 2026))
DEFAULT_SEED = 42
CHECKPOINTS = tuple(range(65, 274, 16))
FIRST_ICDL_DOY = 193
EARLY_ICDL_STATUS = f'Before first ICDL checkpoint (DOY {FIRST_ICDL_DOY})'
VALIDATION_TAG = f'{HOLDOUT_YEARS[0]}_{HOLDOUT_YEARS[-1]}'
INPUT_AVAILABILITY_FILE = f'input_availability_{VALIDATION_TAG}.csv'
XGB_PARAMS = {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.04, 'subsample': 0.8, 'colsample_bytree': 0.8, 'objective': 'reg:squarederror', 'tree_method': 'hist', 'n_jobs': -1}

def save_figure(fig, path, **kwargs):
    """Render before writing; avoid Pillow opening the destination with w+b.

    Commit from a temporary file in the same folder. On an EINVAL/access/sharing
    error replacing the requested filename, retain a unique recovery PNG there.
    This handles a destination-specific problem, not an unwritable filesystem.
    """
    target = Path(path)
    image_format = target.suffix.lstrip('.').lower()
    payload = io.BytesIO()
    fig.savefig(payload, format=image_format, **kwargs)
    pending = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='wb', prefix='.cy2_', suffix='.tmp',
                                         dir=target.parent, delete=False) as handle:
            pending = Path(handle.name)
            handle.write(payload.getvalue())
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.replace(pending, target)
            pending = None
            return target
        except OSError as original:
            recoverable = (original.errno in (errno.EINVAL, errno.EACCES, errno.EPERM)
                           or getattr(original, 'winerror', None) in (5, 32, 33))
            if not recoverable:
                raise
            alternate = target.with_name(target.stem + '_recovered_' + uuid.uuid4().hex + target.suffix)
            os.replace(pending, alternate)
            pending = None
            warnings.warn(f'Could not replace requested figure {str(target)!r}: '
                          f'errno={original.errno}, winerror={getattr(original, "winerror", None)}; '
                          f'{original}. Saved recovery figure: {alternate}')
            print('RECOVERED FIGURE:', alternate, flush=True)
            return alternate
    except OSError as error:
        raise OSError(error.errno,
                      f'Figure rendered, but writing it failed. Target={str(target)!r}; '
                      f'parent={str(target.parent)!r}; winerror={getattr(error, "winerror", None)}; '
                      f'original error: {error}. Check folder access and free disk space.',
                      str(target)) from error
    finally:
        payload.close()
        if pending is not None:
            try:
                pending.unlink(missing_ok=True)
            except OSError:
                warnings.warn(f'Could not remove incomplete temporary figure: {pending}')


def plot_importance_bar(series, title, path, xlabel, top=20):
    series = series.sort_values(ascending=False).head(top).sort_values()
    fig, ax = plt.subplots(figsize=(10, max(4, len(series) * .3 + 1)))
    try:
        ax.barh(series.index, series.values, color='#2a7893')
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', alpha=.2)
        fig.tight_layout()
        save_figure(fig, path, dpi=170)
    finally:
        plt.close(fig)


def write_postfit_summaries(metrics, importance, output_dir):
    """Complete post-fit summaries using saved numbers only, without retraining."""
    output_dir = Path(output_dir)
    if importance.empty:
        warnings.warn('No saved feature_importance/feature_importance.csv; mean importance plots skipped.')
    else:
        required = {'training_mask', 'year', 'doy', 'feature', 'group', 'gain_share'}
        if not required.issubset(importance.columns):
            raise ValueError('Saved importance table is missing columns: ' + str(sorted(required - set(importance.columns))))
        folder = output_dir / 'feature_importance'
        folder.mkdir(parents=True, exist_ok=True)
        for label, group in importance.groupby('training_mask'):
            if group.groupby('feature')['group'].nunique().gt(1).any():
                raise ValueError('Conflicting feature-group labels in saved importance data.')
            groups = group.drop_duplicates('feature').set_index('feature')['group']
            pivot = group.pivot_table(index=['year', 'doy'], columns='feature', values='gain_share', fill_value=0)
            mean = pivot.mean()
            plot_importance_bar(100 * mean, f'{label}: mean importance across evaluated model fits',
                                folder / f'{label}_mean_top_features.png',
                                'Mean share of total training split gain (%)')
            plot_importance_bar(100 * mean.groupby(mean.index.map(groups)).sum(),
                                f'{label}: mean feature-group importance',
                                folder / f'{label}_mean_feature_groups.png',
                                'Mean share of total training split gain (%)')
    if not metrics.training_mask.eq('SAME_YEAR_CDL').all():
        raise ValueError('Final protocol requires SAME_YEAR_CDL training only.')
    control = metrics.loc[metrics.testing_mask.eq('PREVIOUS_CDL')]
    icdl = metrics.loc[metrics.testing_mask.isin(['CLEAN_REBUILT', 'STUDY'])]
    paired = icdl.merge(control, on=['year', 'doy', 'training_mask'],
                        suffixes=('_icdl', '_control'), validate='many_to_one')
    if not paired.n_test_icdl.eq(paired.n_test_control).all():
        raise ValueError('ICDL/control county counts differ.')
    for name in ['r2', 'anomaly_r2', 'mse_skill_vs_trend']:
        paired[name + '_improvement_vs_control'] = paired[name + '_icdl'] - paired[name + '_control']
    for name in ['rmse', 'mae']:
        paired[name + '_improvement_vs_control'] = paired[name + '_control'] - paired[name + '_icdl']
    paired['rmse_improvement_pct_vs_control'] = np.where(
        paired.rmse_control > 0,
        100 * (paired.rmse_control - paired.rmse_icdl) / paired.rmse_control, np.nan)
    paired.to_csv(output_dir / 'icdl_vs_previous_cdl_control.csv', index=False)
    measures = ['r2', 'rmse', 'mae', 'anomaly_r2', 'mse_skill_vs_trend', 'n_test']
    summary = metrics.groupby('testing_mask')[measures].mean()
    summary['evaluated_checkpoints'] = metrics.groupby('testing_mask').size()
    summary['evaluated_years'] = metrics.groupby('testing_mask').year.nunique()
    summary.to_csv(output_dir / 'summary_by_scenario.csv')
    metrics.groupby(['year', 'testing_mask'])[measures].mean().to_csv(
        output_dir / 'summary_by_year.csv')


def plot_comparisons(metrics, cohort, skipped, output_dir):
    """Plot every comparison explicitly and report actual evaluated county counts.

    Existing V5 metrics can be replotted without loading inputs or refitting.
    Missing checkpoints stay NaN so lines never bridge an unavailable month.
    """
    output_dir = Path(output_dir)
    fig_dir = output_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    if 'training_mask' in metrics and not metrics.training_mask.eq('SAME_YEAR_CDL').all():
        raise ValueError('Use only final-protocol results; previous-CDL training was removed.')
    required = {'year', 'doy', 'training_mask', 'testing_mask', 'n_test', 'r2', 'rmse'}
    if metrics.empty or not required.issubset(metrics.columns):
        raise ValueError('Existing model_comparison_metrics.csv is empty or missing required V5 columns.')
    if metrics.duplicated(['year', 'doy', 'training_mask', 'testing_mask']).any():
        raise ValueError('Duplicate metric rows; cannot reliably plot/count these results.')
    labels = {
        ('SAME_YEAR_CDL', 'PREVIOUS_CDL'): 'Previous-year CDL control (same-year training)',
        ('SAME_YEAR_CDL', 'FINAL_CDL'): 'Same-year train → final CDL (hindsight)',
        ('SAME_YEAR_CDL', 'CLEAN_REBUILT'): 'Same-year train → OUR ICDL test',
        ('SAME_YEAR_CDL', 'STUDY'): 'Same-year train → PUBLISHED ICDL test',
    }
    styles = {
        ('SAME_YEAR_CDL', 'PREVIOUS_CDL'): dict(color='#777777', marker='x', linestyle=':', markersize=6),
        ('SAME_YEAR_CDL', 'FINAL_CDL'): dict(color='#26803d', marker='^', linestyle='--', markersize=6),
        ('SAME_YEAR_CDL', 'CLEAN_REBUILT'): dict(color='#db6b00', marker='o', linestyle='-', markersize=5),
        ('SAME_YEAR_CDL', 'STUDY'): dict(color='#803ea0', marker='D', linestyle='--', markersize=9,
                                        markerfacecolor='none', markeredgewidth=1.8, zorder=10),
    }
    count_columns = ['year', 'doy', 'training_mask', 'testing_mask', 'n_test']
    if 'n_train' in metrics:
        count_columns.append('n_train')
    metrics[count_columns].rename(columns={'n_test': 'counties_predicted_and_evaluated',
        'n_train': 'training_county_years'}).to_csv(output_dir / 'county_prediction_counts.csv', index=False)
    status_rows = []
    for year, group in metrics.groupby('year'):
        doys = sorted(group.doy.astype(int).unique())
        common = {}
        for doy, part in group.groupby('doy'):
            if part.n_test.nunique() != 1:
                raise ValueError(f'{year} DOY {doy}: these results do not share a common test cohort.')
            common[int(doy)] = int(part.n_test.iloc[0])
        missing = {}
        for family in ['CLEAN_REBUILT', 'STUDY']:
            for doy in doys:
                present = group[(group.training_mask == 'SAME_YEAR_CDL') &
                                (group.testing_mask == family) & (group.doy == doy)]
                reason = 'Evaluated' if not present.empty else 'No saved evaluation'
                if present.empty and not skipped.empty:
                    found = skipped[(skipped.year == year) & (skipped.doy == doy) & (skipped.scenario == family)]
                    if not found.empty:
                        reason = '; '.join(found.reason.astype(str).unique())
                missing[(family, doy)] = None if not present.empty else reason
                if family == 'STUDY':
                    month = month_for_checkpoint(doy)
                    status_rows.append(dict(year=int(year), doy=int(doy), status=reason,
                        counties_predicted=int(present.n_test.iloc[0]) if not present.empty else 0,
                        expected_filename=f'Corn_MODIS_{int(year)}_STUDY_{month}.csv' if month else ''))

        def draw_curves(axes, keys, plot_doys):
            plot_ticks = [f'{d}\nN={common[d]:,}' for d in plot_doys]
            for key in keys:
                values = group[(group.training_mask == key[0]) & (group.testing_mask == key[1])]
                values = values.set_index('doy').reindex(plot_doys)
                label = labels[key]
                if values.r2.notna().sum() == 0:
                    label += ' [no evaluated data]'
                for ax, metric, ylabel in zip(axes, ['r2', 'rmse'], ['County yield R²', 'RMSE (bu/acre)']):
                    ax.plot(plot_doys, values[metric], linewidth=2, label=label, **styles[key])
                    ax.set_ylabel(ylabel)
                    ax.set_xticks(plot_doys, plot_ticks)
                    ax.set_xlabel('Forecast DOY | N = common counties predicted and evaluated')
                    ax.grid(alpha=.2)
                    ax.margins(x=.06)

        def draw_comparison(plot_doys, suffix=''):
            fig = plt.figure(figsize=(15, 9), layout='constrained')
            grid = fig.add_gridspec(3, 2, height_ratios=[3.5, .8, 1.5])
            axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
            draw_curves(axes, list(labels), plot_doys)
            legend_ax = fig.add_subplot(grid[1, :]); legend_ax.axis('off')
            legend_ax.legend(*axes[0].get_legend_handles_labels(), loc='center', ncol=2, fontsize=9)
            table_ax = fig.add_subplot(grid[2, :]); table_ax.axis('off')
            row_labels = ['Common counties predicted (all plotted models)',
                          'Previous CDL: eligible before matching', 'Final CDL: eligible before matching',
                          'Our ICDL: eligible before matching', 'Published ICDL: eligible before matching']
            cells = [[f'{common[d]:,}' for d in plot_doys]]
            compact = len(plot_doys) > 8
            for family in ['PREVIOUS_CDL', 'FINAL_CDL', 'CLEAN_REBUILT', 'STUDY']:
                row = []
                for doy in plot_doys:
                    reason = missing.get((family, doy))
                    if reason:
                        row.append('—' if compact else 'Not evaluated')
                    elif not cohort.empty:
                        found = cohort[(cohort.year == year) & (cohort.doy == doy) & (cohort.scenario == family)]
                        row.append(f'{int(found.eligible_counties.iloc[0]):,}' if not found.empty else ('—' if compact else 'Not recorded'))
                    else:
                        row.append('—' if compact else 'Not recorded')
                cells.append(row)
            label_width = .27 if compact else .40
            table = table_ax.table(cellText=[[label] + row for label, row in zip(row_labels, cells)],
                colLabels=['County coverage' + (' (— = no value)' if compact else '')] + [f'DOY {d}' for d in plot_doys],
                cellLoc='center', loc='center', colWidths=[label_width] + [(1-label_width) / len(plot_doys)] * len(plot_doys))
            table.auto_set_font_size(False); table.set_fontsize(8 if compact else 9); table.scale(1, 1.55)
            for (row, col), cell in table.get_celld().items():
                if row == 0:
                    cell.set_facecolor('#e4edf3'); cell.set_text_props(weight='bold')
                if col == 0:
                    cell.set_text_props(ha='left')
            heading = f'{int(year)}: CDL / ICDL comparison'
            if suffix:
                heading += f' (DOY {min(plot_doys)}–{max(plot_doys)})'
            fig.suptitle(heading + '\nSame fitted same-year-CDL model; common test counties at each DOY', fontsize=14)
            save_figure(fig, fig_dir / f'model_comparison_{int(year)}{suffix}.png', dpi=180)
            plt.close(fig)

        draw_comparison(doys)
        icdl_doys = [doy for doy in doys if doy >= FIRST_ICDL_DOY]
        if icdl_doys:
            draw_comparison(icdl_doys, suffix=f'_doy{FIRST_ICDL_DOY}_onward')

        if group.testing_mask.isin(['CLEAN_REBUILT', 'STUDY']).any():
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            draw_curves(axes, [('SAME_YEAR_CDL', 'CLEAN_REBUILT'), ('SAME_YEAR_CDL', 'STUDY')], doys)
            notes = [f'ICDL evaluation starts at DOY {FIRST_ICDL_DOY}.'] if min(doys) < FIRST_ICDL_DOY else []
            for family, display_label in [('CLEAN_REBUILT', 'Our'), ('STUDY', 'Published')]:
                absent = [str(d) for d in doys if d >= FIRST_ICDL_DOY and missing[(family, d)] is not None]
                if absent:
                    notes.append(f'{display_label} ICDL not evaluated at DOY ' + ', '.join(absent))
            fig.suptitle(f'{int(year)}: our ICDL versus published ICDL\nSame fitted same-year-CDL model; identical evaluation counties', fontsize=13)
            fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, .08), ncol=2, fontsize=9)
            footer = '\n'.join(notes) if notes else 'Hollow purple diamonds identify published ICDL, including when curves overlap.'
            fig.text(.5, .02, footer, ha='center', fontsize=9)
            fig.tight_layout(rect=[0, .15, 1, .91])
            save_figure(fig, fig_dir / f'our_vs_published_icdl_{int(year)}.png', dpi=180)
            plt.close(fig)
        if {'anomaly_r2', 'mse_skill_vs_trend'}.issubset(group.columns):
            tick_labels = [f'{d}\nN={common[d]:,}' for d in doys]
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            for key, label in labels.items():
                values = group[(group.training_mask == key[0]) & (group.testing_mask == key[1])]
                values = values.set_index('doy').reindex(doys)
                for ax, metric, ylabel in zip(axes, ['anomaly_r2', 'mse_skill_vs_trend'],
                                             ['Yield-anomaly R²', 'MSE skill relative to county yield trend']):
                    ax.plot(doys, values[metric], label=label, **styles[key])
                    ax.set_xticks(doys, tick_labels)
                    ax.set_xlabel('Forecast DOY | common evaluated counties')
                    ax.set_ylabel(ylabel)
                    ax.axhline(0, color='gray', linewidth=.8)
                    ax.grid(alpha=.2)
            fig.suptitle(f'{int(year)}: performance beyond the historical county yield trend')
            fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=8)
            fig.tight_layout(rect=[0, .15, 1, .94])
            save_figure(fig, fig_dir / f'anomaly_and_trend_skill_{int(year)}.png', dpi=180)
            plt.close(fig)

    status = pd.DataFrame(status_rows)
    status.to_csv(output_dir / 'published_icdl_status.csv', index=False)
    if status.doy.lt(FIRST_ICDL_DOY).any():
        print(f'ICDL evaluation starts at DOY {FIRST_ICDL_DOY}; earlier checkpoints use CDL only.')
    absent = status[(status.status != 'Evaluated') & status.doy.ge(FIRST_ICDL_DOY)]
    if not absent.empty:
        print('\nPUBLISHED ICDL NOT EVALUATED — no values were invented:')
        print(absent[['year', 'doy', 'status', 'expected_filename']].to_string(index=False))
        print('If inputs are now available, run again WITHOUT --plots-only to evaluate them.')
    print('Comparison figures:', fig_dir)
    print('County counts: county_prediction_counts.csv | Published availability: published_icdl_status.csv')


def utc_naive(values):
    """Normalize ISO dates/timestamps to UTC before dropping timezone metadata."""
    parsed = pd.to_datetime(values, errors='coerce', utc=True, format='ISO8601')
    if isinstance(parsed, pd.Series):
        return parsed.dt.tz_convert(None)
    if isinstance(parsed, (pd.Timestamp, pd.DatetimeIndex)):
        return parsed.tz_convert(None)
    return parsed  # NaT


def strict_unique_files(paths, label):
    """A logical input may have identical copies, never conflicting replacements."""
    groups = {}
    for path in sorted(set(map(str, paths))):
        stem = re.sub(r'\s*\(\d+\)$', '', Path(path).stem).lower()
        groups.setdefault(stem + Path(path).suffix.lower(), []).append(path)
    result = []
    for copies in groups.values():
        hashes = {hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in copies}
        if len(hashes) > 1:
            raise ValueError(f'{label}: conflicting files share a normalized name; no newest-file selection.\n'
                             + '\n'.join(copies) + '\nKeep the intended file or use distinct year-specific names.')
        result.append(copies[0])
    return sorted(result)


def clean_fips(series):
    """Normalize county identifiers; malformed and missing identifiers stay missing."""
    text = series.astype('string').str.strip().str.replace(r'\.0+$', '', regex=True)
    valid = text.str.fullmatch(r'\d{1,5}', na=False)
    text = text.where(valid).str.zfill(5)
    valid = text.str[:2].ne('00') & text.str[2:].ne('000')
    return text.where(valid)


def drop_bad_fips(frame, column, label):
    result = frame.copy()
    result[column] = clean_fips(result[column])
    bad = result[column].isna()
    if bad.any():
        warnings.warn(f'{label}: dropped {int(bad.sum())} rows with missing/malformed county FIPS.')
    return result.loc[~bad].copy()


def survey_rows(frame):
    """Keep the annual Survey series when NASS supplies a program field."""
    program = next((c for c in frame if str(c).strip().lower() in ('program', 'source_desc')), None)
    if program is None:
        warnings.warn('NASS input has no Program/source_desc column; Survey provenance is unverified.')
        return frame.copy()
    keep = frame[program].astype('string').str.strip().str.upper().eq('SURVEY').fillna(False)
    if not keep.any():
        raise ValueError('NASS input has a program field but no SURVEY rows. Supply the annual Survey export.')
    print(f'NASS Survey filter: kept {int(keep.sum())} of {len(frame)} rows.')
    return frame.loc[keep].copy()


def parse_vegetation_scales(entries):
    names = ['NDVI', 'EVI_scaled', 'EVI2', 'NDMI', 'NDWI', 'NIRv', 'GCI']
    scales = dict.fromkeys(names, 1.0)
    for entry in entries:
        name, sep, value = entry.partition('=')
        if not sep or name not in scales:
            raise ValueError('Expected --vegetation-scale INDEX=FACTOR; indices: ' + ', '.join(names))
        factor = float(value)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError('Vegetation scale factors must be finite and positive.')
        scales[name] = factor
    return scales


def validate_vegetation_units(frame, scales, label):
    """Apply declared units. Range checks detect errors; they cannot infer all units."""
    result = frame.copy()
    bounds = {'NDVI': (-1, 1), 'EVI_scaled': (-0.2, 1), 'EVI2': (-2.5, 2.5),
              'NDMI': (-1, 1), 'NDWI': (-1, 1), 'NIRv': (-1, 1)}
    for name, scale in scales.items():
        values = pd.to_numeric(result[name], errors='coerce') * scale
        if np.isinf(values).any():
            raise ValueError(f'{label}: infinite {name} values.')
        result[name] = values
        good = values.dropna()
        if name in bounds:
            lo, hi = bounds[name]
            if ((good < lo - 1e-6) | (good > hi + 1e-6)).any():
                raise ValueError(f'{label}: {name} outside expected scaled range [{lo}, {hi}]. '
                                 'Check fill values and exporter units; use --vegetation-scale only with '
                                 'documented units. No automatic rescaling is performed.')
        elif (good < -1 - 1e-6).any():
            raise ValueError(f'{label}: GCI below -1 is inconsistent with positive NIR/green reflectance.')
        elif (good > 100).any():
            warnings.warn(f'{label}: extreme GCI values; inspect reflectance QA and documented units. '
                          'GCI has no universal upper bound; values were not rescaled or clipped.')
    return result


def evaluation_metrics(actual, predicted, trend, small_threshold=30):
    actual, predicted, trend = [np.asarray(v, dtype=float) for v in (actual, predicted, trend)]
    anomaly = actual - trend
    predicted_anomaly = predicted - trend
    n = len(actual)
    # Undefined constant-target R2 remains NaN instead of being silently replaced with 0 or 1.
    def score(y, p):
        return float(r2_score(y, p)) if len(y) >= 2 and np.ptp(y) > 0 else np.nan
    mse = float(np.mean((actual - predicted) ** 2))
    trend_mse = float(np.mean(anomaly ** 2))
    return dict(r2=score(actual, predicted), rmse=float(np.sqrt(mse)),
                mae=float(np.mean(np.abs(actual - predicted))),
                anomaly_r2=score(anomaly, predicted_anomaly),
                trend_baseline_rmse=float(np.sqrt(trend_mse)),
                mse_skill_vs_trend=1 - mse / trend_mse if trend_mse > 0 else np.nan,
                small_cohort=n < small_threshold)


def month_for_checkpoint(doy):
    # Preserve the late-season mask schedule; no ICDL is used before it starts.
    if doy < FIRST_ICDL_DOY:
        return None
    return 'JUNE' if doy <= 209 else ('JULY' if doy <= 241 else 'AUGUST')


def required_icdl_families(year, doy, args):
    if month_for_checkpoint(doy) is None:
        return set()
    return {'STUDY'} | ({'CLEAN_REBUILT'} if year in args.require_our_years else set())


def selected_required_masks(args):
    months = sorted(set(filter(None, map(month_for_checkpoint, args.doys))))
    required = {(int(y), 'STUDY', month) for y in args.test_years for month in months}
    required.update((int(y), 'CLEAN_REBUILT', month) for y in args.test_years
                    if y in args.require_our_years for month in months)
    return required


def check_corrected_study_inputs(exports, args, output_dir):
    required = selected_required_masks(args)
    rows = []
    missing = []
    for year in sorted(set(args.test_years)):
        for family in ['STUDY','CLEAN_REBUILT']:
            for month in ['JUNE','JULY','AUGUST']:
                key = (year,family,month)
                path = exports.get(key)
                rows.append(dict(year=year, family=family, month=month, required=key in required,
                                 available=path is not None, path=path or '',
                                 label='Corrected published ICDL' if family=='STUDY' else 'Our ICDL'))
                if key in required and path is None:
                    missing.append(f'Corn_MODIS_{year}_{family}_{month}.csv')
        for family in ['FINAL_CDL','PREVIOUS_CDL']:
            if (year,family,None) not in exports:
                missing.append(f'{year} annual {family} MODIS export')
        same = {y for y,f,m in exports if m is None and f=='FINAL_CDL' and y<year}
        if len(same)<3:
            missing.append(f'{year}: at least three earlier annual same-year CDL exports')
    pd.DataFrame(rows).to_csv(Path(output_dir)/INPUT_AVAILABILITY_FILE,index=False)
    if missing:
        raise ValueError('Required inputs are missing; no models were fitted:\n  '+'\n  '.join(missing)+
                         f'\nUse corrected STUDY files and CLEAN_REBUILT for our ICDLs; inspect {INPUT_AVAILABILITY_FILE}.')
    print('PRE-FIT FILE CHECK PASSED: annual inputs and any required ICDL months are present.')
    optional_missing = [f"{r['year']} {r['month']}" for r in rows if r['family']=='CLEAN_REBUILT' and not r['available'] and not r['required']]
    if optional_missing:
        print('Our ICDL unavailable (will be explicitly reported): '+', '.join(optional_missing))


def validate_corrected_study_results(metrics, predictions, args, output_dir):
    destination = Path(output_dir)
    keys = ['training_mask','testing_mask','year','doy']
    if metrics.duplicated(keys).any() or predictions.duplicated(keys+['FIPS']).any():
        raise ValueError('Duplicate result keys: cannot validate the run.')
    if not metrics.training_mask.eq('SAME_YEAR_CDL').all() or not predictions.training_mask.eq('SAME_YEAR_CDL').all():
        raise ValueError('Previous-CDL training is not part of the final protocol.')
    expected = set()
    for year in args.test_years:
        for doy in args.doys:
            families = {'PREVIOUS_CDL', 'FINAL_CDL'} | required_icdl_families(year, doy, args)
            expected.update(('SAME_YEAR_CDL', family, year, doy) for family in families)
    actual = set(metrics[keys].itertuples(index=False,name=None))
    missing = expected-actual
    if missing:
        raise ValueError('Required evaluations did not finish: '+str(sorted(missing)))
    for frame in (metrics, predictions):
        too_early = frame.doy.lt(FIRST_ICDL_DOY) & frame.testing_mask.isin(['STUDY', 'CLEAN_REBUILT'])
        if too_early.any():
            raise ValueError('Found an ICDL evaluation before the first scheduled ICDL checkpoint.')
    for (year,doy), group in predictions.groupby(['year','doy']):
        reference = None
        for (training,testing), part in group.groupby(['training_mask','testing_mask']):
            value = part.set_index('FIPS')[['yield_bu_acre','hist_yield_trend']].sort_index()
            if reference is None:
                reference = value
            elif not value.index.equals(reference.index) or not np.allclose(value.values,reference.values,rtol=0,atol=1e-9):
                raise ValueError(f'{year} DOY {doy}: scenarios do not share identical evaluated counties/targets.')
            score = metrics.loc[metrics.year.eq(year)&metrics.doy.eq(doy)&metrics.training_mask.eq(training)&metrics.testing_mask.eq(testing)]
            if len(score)!=1 or int(score.n_test.iloc[0])!=len(part):
                raise ValueError('Prediction count does not match the reported metric.')
    audit = pd.read_csv(destination/'training_audit.csv')
    if (not audit.training_mask.eq('SAME_YEAR_CDL').all()
            or audit.duplicated(['test_year', 'doy']).any()
            or len(audit) != len(set(args.test_years))*len(set(args.doys))):
        raise ValueError('Expected one same-year-CDL model fit per year/checkpoint.')
    if not audit.train_max_year.lt(audit.test_year).all():
        raise ValueError('Training audit includes a current/future test year.')
    study = metrics.loc[metrics.training_mask.eq('SAME_YEAR_CDL')&metrics.testing_mask.eq('STUDY')]
    own = metrics.loc[metrics.training_mask.eq('SAME_YEAR_CDL')&metrics.testing_mask.eq('CLEAN_REBUILT')]
    joined = study.merge(own,on=['year','doy'],suffixes=('_study','_our'),validate='one_to_one')
    for metric in ['r2','rmse','mae','anomaly_r2','mse_skill_vs_trend']:
        joined['delta_'+metric+'_study_minus_our'] = joined[metric+'_study']-joined[metric+'_our']
    joined.to_csv(destination/'corrected_study_vs_our.csv',index=False)
    lines=['RUN VALIDATION PASSED',
           f'Years: {sorted(set(args.test_years))}; seed={args.seed}; trees={args.trees}.',
           f'Published evaluations: {len(study)}/{sum(row[1] == "STUDY" for row in expected)} scheduled.',
           f'Before DOY {FIRST_ICDL_DOY}, only the CDL scenarios are evaluated.',
           'Required scenarios completed; counties/observed yields/trends match across masks per checkpoint.',
           'Only same-year-CDL training; one fitted model per year/checkpoint.',
           'Previous-year CDL is retained only as an inference control.',
           'All audited training years precede the evaluation year.','']
    for year in sorted(set(args.test_years)):
        a = study.loc[study.year.eq(year)]
        b = own.loc[own.year.eq(year)]
        counts = f'{int(a.n_test.min())}–{int(a.n_test.max())}' if not a.empty else 'not evaluated'
        lines.append(f'{year}: published {len(a)} checkpoints; our ICDL {len(b)} checkpoints; '
                     f'published county counts {counts}.')
    lines.extend(['','Compare metrics, corrected_study_vs_our.csv, icdl_vs_previous_cdl_control.csv and figures/.',
                  'Positive delta_R2 favors STUDY; negative delta_RMSE/MAE favors STUDY.',
                  'This checks pipeline consistency, not proof of classification accuracy or historical release dates.',
                  'PRISM remains retrospective. Review input_modis_audit.csv for missing timing metadata.'])
    report='\n'.join(lines)+'\n'
    (destination/'run_validation_report.txt').write_text(report,encoding='utf-8')
    print('\n'+report)


def parse_args():
    parser = argparse.ArgumentParser(description='Final 200-tree county yield comparison: same-year CDL training; previous-CDL control.')
    parser.add_argument('--input-dir', default=r'D:\corn_yield\model_inputs')
    parser.add_argument('--work-dir', default=None, help='Default: a new unique run folder beside inputs.')
    parser.add_argument('--output-dir', default=None, help='Default: a new unique folder under yield_model_results.')
    parser.add_argument('--test-years', nargs='+', type=int, choices=HOLDOUT_YEARS,
                        default=list(HOLDOUT_YEARS), help='Holdout years; default: 2022–2025.')
    parser.add_argument('--doys', nargs='+', type=int, choices=CHECKPOINTS, default=list(CHECKPOINTS),
                        metavar='DOY', help='Forecast cutoffs; default: all 14 from DOY 65 through 273.')
    parser.add_argument('--trees', type=int, default=200, help='Final configuration: 200 XGBoost trees.')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help='XGBoost random seed; default: 42.')
    parser.add_argument('--jobs', type=int, default=-1)
    parser.add_argument('--plots-only', action='store_true', help='Recover comparison/count graphs, mean importance and ICDL/control deltas from saved V5 results without retraining.')
    parser.add_argument('--no-dossier', action='store_true', help='Skip the automatic dossier PDF and PNGs after a successful full-season run.')
    parser.add_argument('--small-cohort-threshold', type=int, default=30,
                        help='Flag smaller evaluation cohorts without silently removing them.')
    parser.add_argument('--vegetation-scale', action='append', default=[], metavar='INDEX=FACTOR',
                        help='Explicit multiplier for an index in ALL loaded MODIS files. Default: already scaled. '
                             'Example: --vegetation-scale NDVI=0.0001. Never mix raw and scaled files.')
    parser.add_argument('--require-our-years', nargs='*', type=int, choices=HOLDOUT_YEARS,
                        default=list(HOLDOUT_YEARS), help='Require our monthly ICDLs in these holdout years.')
    parser.add_argument('--check-inputs-only',action='store_true',
                        help='Check required files and MODIS metadata without fitting. Does not validate yield/weather/soils.')
    args = parser.parse_args()
    run_root = Path(args.input_dir).resolve().parent
    tag = (f'final_{min(args.test_years)}_{max(args.test_years)}_'
           f'{args.trees}trees_seed{args.seed}_'
           + pd.Timestamp.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    if args.plots_only and args.output_dir is None:
        parser.error('--plots-only requires the existing --output-dir.')
    args.work_dir = args.work_dir or str(run_root / ('yield_model_work_' + tag))
    args.output_dir = args.output_dir or str(run_root / 'yield_model_results' / tag)
    return args


def build_dossier_for_run(output_dir, args):
    if args.no_dossier or set(args.doys) != set(CHECKPOINTS):
        return
    here = Path(__file__).resolve().parent
    plotter = here / 'make_corn_yield_dossier_figures.py'
    references = here / 'dossier_figure_inputs.zip'
    missing = [path.name for path in (plotter, references) if not path.is_file()]
    if missing:
        print('Dossier skipped; place these files next to the model script: ' + ', '.join(missing))
        return

    years = sorted(set(args.test_years))
    figures = output_dir / 'dossier_figures'
    command = [sys.executable, '-u', str(plotter), '--years', *map(str, years),
               '--run', str(output_dir), '--references', str(references),
               '--output-dir', str(figures), '--pdf']
    paired = here / 'paired_metrics.csv'
    if paired.is_file():
        command.extend(['--ablation-metrics', str(paired)])
    saved_top = here / 'saved_results' / 'top_feature_metrics_2025.csv'
    if years == [2025] and saved_top.is_file():
        command.extend(['--top-feature-metrics', str(saved_top)])

    print('\nBuilding dossier figures from this run...', flush=True)
    result = subprocess.run(command, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    if result.returncode != 0:
        raise SystemExit(f'Dossier generation failed. The completed model results are saved in {output_dir}. '
                         f'See the plotting output above and the manifest in {figures}, if available.')
    print('PDF from this live run:', figures / 'dossier_figures.pdf')


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ARGS = parse_args()
    if ARGS.small_cohort_threshold < 2:
        raise ValueError("--small-cohort-threshold must be at least 2.")
    if ARGS.trees < 1:
        raise ValueError('--trees must be positive.')
    VEG_SCALES = parse_vegetation_scales(ARGS.vegetation_scale)
    INPUT_DIR = os.path.abspath(ARGS.input_dir)
    WORK_DIR = os.path.abspath(ARGS.work_dir)
    OUTPUT_DIR_BASE = os.path.abspath(ARGS.output_dir)
    if ARGS.plots_only:
        result_root = Path(OUTPUT_DIR_BASE)
        metrics_path = result_root / 'model_comparison_metrics.csv'
        if not metrics_path.is_file():
            raise FileNotFoundError(f'No saved metrics: {metrics_path}. Run without --plots-only first.')
        def read_optional_result(name):
            path = result_root / name
            if not path.is_file():
                return pd.DataFrame()
            try:
                return pd.read_csv(path)
            except pd.errors.EmptyDataError:
                return pd.DataFrame()
        metrics = pd.read_csv(metrics_path)
        plot_comparisons(metrics, read_optional_result('test_cohort_audit.csv'),
                         read_optional_result('skipped_scenarios.csv'), result_root)
        write_postfit_summaries(metrics,
                               read_optional_result('feature_importance/feature_importance.csv'), result_root)
        print('PLOT RECOVERY COMPLETE: comparison graphs and available post-fit summaries regenerated; no models retrained.')
        print('Original predictions and metrics were not changed. This does not reconstruct run_config.json.')
        raise SystemExit(0)
    print('✓ imports ready')
    print('Input directory :', INPUT_DIR)
    print('Work directory  :', WORK_DIR)
    print('Output directory:', OUTPUT_DIR_BASE)
    print('Model version    :', MODEL_VERSION)
    print('Feature policy   : vegetation + veg anomalies + causal county yield trend + year + 15 compact PRISM + AWC100 + 20 CEC')
    print('Holdout years    :', ', '.join(map(str, sorted(set(ARGS.test_years)))))
    print('Historical-yield baseline: expanding county linear trend using prior observed yields only.')
    if not os.path.isdir(INPUT_DIR):
        raise FileNotFoundError(f'Input directory does not exist:\n{INPUT_DIR}')
    # Avoid deleting staged data when users accidentally point work/output at their inputs.
    for generated in (Path(WORK_DIR).resolve(), Path(OUTPUT_DIR_BASE).resolve()):
        root = Path(INPUT_DIR).resolve()
        if generated == root or generated in root.parents:
            raise ValueError('Work/output must not equal or contain the input directory.')
    DATA_DIR = os.path.join(WORK_DIR, 'data')
    source_csvs = []
    source_zips = []
    work_resolved = Path(WORK_DIR).resolve()
    output_resolved = Path(OUTPUT_DIR_BASE).resolve()
    input_root = Path(INPUT_DIR)

    def _outside_generated_dirs(path):
        """Return True only for source files outside work/output trees."""
        resolved = path.resolve()
        for generated_root in (work_resolved, output_resolved):
            try:
                resolved.relative_to(generated_root)
                return False
            except ValueError:
                pass
        return True
    for pattern in ('*.csv', '*.CSV'):
        for path in input_root.rglob(pattern):
            if path.is_file() and _outside_generated_dirs(path):
                source_csvs.append(path)
    for pattern in ('*.zip', '*.ZIP'):
        for path in input_root.rglob(pattern):
            if path.is_file() and _outside_generated_dirs(path):
                source_zips.append(path)
    source_csvs = sorted(set(source_csvs))
    source_zips = sorted(set(source_zips))
    print('\nSource CSV files:', len(source_csvs))
    print('Source ZIP files:', len(source_zips))
    if len(source_csvs) == 0 and len(source_zips) == 0:
        raise FileNotFoundError('No CSV or ZIP inputs were found under:\n' + INPUT_DIR)
    stage_manifest_path = Path(WORK_DIR) / 'input_stage_manifest.json'
    stage_signature = {str(src.relative_to(input_root)): hashlib.sha256(src.read_bytes()).hexdigest()
                       for src in source_csvs + source_zips}
    reuse_stage = False
    if stage_manifest_path.is_file() and Path(DATA_DIR).is_dir():
        try:
            previous_stage = json.loads(stage_manifest_path.read_text())
            # Check staged bytes too: manual changes or missing files trigger a rebuild.
            actual_staged = {str(p.relative_to(DATA_DIR)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in Path(DATA_DIR).rglob('*') if p.is_file()}
            reuse_stage = (previous_stage.get('sources') == stage_signature
                           and previous_stage.get('staged') == actual_staged)
        except (ValueError, OSError):
            reuse_stage = False
    os.makedirs(OUTPUT_DIR_BASE, exist_ok=True)
    if reuse_stage:
        print('Reusing verified unchanged staged inputs.')
    else:
        if os.path.exists(DATA_DIR):
            shutil.rmtree(DATA_DIR)
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(OUTPUT_DIR_BASE, exist_ok=True)
        for src in source_csvs:
            rel = src.relative_to(Path(INPUT_DIR))
            dst = Path(DATA_DIR) / 'direct_csv' / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        for n, src in enumerate(sorted(source_zips), start=1):
            safe_name = re.sub('[^A-Za-z0-9._-]+', '_', src.stem)
            extract_dir = Path(DATA_DIR) / 'zip_extract' / f'{n:03d}_{safe_name}'
            extract_dir.mkdir(parents=True, exist_ok=True)
            print('Extracting:', src.name)
            with zipfile.ZipFile(src, 'r') as z:
                z.extractall(extract_dir)
        staged_hashes = {str(p.relative_to(DATA_DIR)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in Path(DATA_DIR).rglob('*') if p.is_file()}
        stage_manifest_path.write_text(json.dumps({'sources': stage_signature, 'staged': staged_hashes}, indent=2))
    all_csvs = sorted(str(p) for p in Path(DATA_DIR).rglob('*') if p.is_file() and p.suffix.lower() == '.csv')
    print('\nTotal staged CSV files:', len(all_csvs))
    for f in sorted(all_csvs)[:50]:
        print(' ', os.path.basename(f))
    same_year_csvs = []
    final_cdl_historical_candidates = []
    prism_csvs = []
    yield_candidates = []
    for f in all_csvs:
        name = os.path.basename(f)
        lower = name.lower()
        if 'corn_modis_same_year' in lower:
            same_year_csvs.append(f)
            continue
        if re.match('^corn_modis_20\\d{2}_final_cdl(?:\\s*\\(\\d+\\))?\\.csv$', lower, flags=re.IGNORECASE):
            final_cdl_historical_candidates.append(f)
            continue
        if 'prism' in lower or 'cornbelt_prism_weather' in lower:
            prism_csvs.append(f)
            continue
        if 'yield' in lower and 'modis' not in lower and ('prism' not in lower) and ('weather' not in lower) and ('fixed_data' not in lower):
            yield_candidates.append(f)
    same_year_csvs = sorted(same_year_csvs)
    final_cdl_historical_candidates = sorted(final_cdl_historical_candidates)
    prism_csvs = sorted(prism_csvs)
    yield_candidates = sorted(yield_candidates)

    def _normalized_download_name(path):
        name = os.path.basename(path)
        stem, ext = os.path.splitext(name)
        stem = re.sub('\\s*\\(\\d+\\)$', '', stem)
        return stem.lower() + ext.lower()

    def _dedupe_file_list(paths):
        return strict_unique_files(paths, 'Input discovery')
    same_year_csvs = _dedupe_file_list(same_year_csvs)
    final_cdl_historical_candidates = _dedupe_file_list(final_cdl_historical_candidates)
    prism_csvs = _dedupe_file_list(prism_csvs)
    yield_candidates = _dedupe_file_list(yield_candidates)
    print('\n' + '=' * 75)
    print('CANONICAL MODEL INPUTS')
    print('=' * 75)
    print('Same-year historical MODIS:', len(same_year_csvs))
    print('Historical FINAL_CDL fallback candidates:', len(final_cdl_historical_candidates))
    print('PRISM weather files:', len(prism_csvs))
    print('Yield candidates:', len(yield_candidates))
    print('=' * 75)
    print('\nSame-year files:')
    for f in same_year_csvs:
        print(' ', os.path.basename(f))
    print('\nFINAL_CDL fallback candidates:')
    for f in final_cdl_historical_candidates:
        print(' ', os.path.basename(f))
    print('\nPRISM files:')
    for f in prism_csvs:
        print(' ', os.path.basename(f))
    VEG_INDICES = ['NDVI', 'EVI_scaled', 'EVI2', 'NDMI', 'NDWI', 'NIRv', 'GCI']

    def build_gee_wide(csv_list, label='GEE', force_year=None):
        dfs = []
        if len(csv_list) == 0:
            print(f'⚠ No files for {label}')
            return pd.DataFrame()
        for f in csv_list:
            print('Loading:', os.path.basename(f))
            df = pd.read_csv(f, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            cropsmart_aliases = {'CS_NDVI': 'NDVI', 'CS_EVI': 'EVI_scaled', 'CS_EVI2': 'EVI2', 'CS_NDMI': 'NDMI', 'CS_NDWI': 'NDWI', 'CS_NIRv': 'NIRv', 'CS_GCI': 'GCI'}
            rename_map = {src_col: dst_col for src_col, dst_col in cropsmart_aliases.items() if src_col in df.columns and dst_col not in df.columns}
            if rename_map:
                print('  Normalizing CropSmart columns:', ', '.join((f'{src_col}->{dst_col}' for src_col, dst_col in rename_map.items())))
                df = df.rename(columns=rename_map)
            if 'GEOID' not in df.columns:
                if 'FIPS' in df.columns:
                    df = df.rename(columns={'FIPS': 'GEOID'})
                else:
                    print('Skipping — no GEOID/FIPS:', os.path.basename(f))
                    continue
            if 'year' not in df.columns:
                if force_year is not None:
                    df['year'] = force_year
                else:
                    raise KeyError(f'{os.path.basename(f)} has no year.')
            needed = ['GEOID', 'date', 'year'] + VEG_INDICES
            missing = [c for c in needed if c not in df.columns]
            if len(missing) > 0:
                print('Skipping:', os.path.basename(f))
                print('Missing:', missing)
                continue
            df = df[needed].copy()
            df = drop_bad_fips(df, 'GEOID', str(f))
            df['year'] = pd.to_numeric(df['year'], errors='coerce')
            df['date'] = utc_naive(df['date'])
            df['DOY'] = df['date'].dt.dayofyear
            for col in VEG_INDICES:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            df = validate_vegetation_units(df, VEG_SCALES, str(f))
            df = df[df['year'].notna() & df['DOY'].notna()].copy()
            df['year'] = df['year'].astype(int)
            df['DOY'] = df['DOY'].astype(int)
            dfs.append(df)
        if len(dfs) == 0:
            raise RuntimeError(f'No usable {label} data.')
        gee_long = pd.concat(dfs, ignore_index=True)
        print('\nRaw long shape:', gee_long.shape)
        duplicates = gee_long.duplicated(subset=['GEOID', 'year', 'DOY'], keep=False)
        print('Duplicate GEOID-year-DOY rows:', int(duplicates.sum()))
        if duplicates.any():
            duplicate_examples = gee_long.loc[duplicates, ['GEOID', 'year', 'DOY']].drop_duplicates().head(20)
            raise ValueError(f'{label}: duplicate GEOID-year-DOY observations detected. The audited workflow will NOT silently average overlapping MODIS inputs. This usually means both an annual whole-Corn-Belt export and overlapping state-level files are present, or duplicate source products were staged. First duplicate keys:\n{duplicate_examples.to_string(index=False)}')
        wide_parts = []
        for col in VEG_INDICES:
            temp = gee_long.pivot_table(index=['GEOID', 'year'], columns='DOY', values=col, aggfunc='mean')
            temp.columns = [f'{col}_DOY_{int(d)}' for d in temp.columns]
            wide_parts.append(temp)
        gee_wide = pd.concat(wide_parts, axis=1).reset_index().sort_values(['GEOID', 'year']).reset_index(drop=True)
        print(f'\n{label} wide shape:', gee_wide.shape)
        print('County-years:', gee_wide[['GEOID', 'year']].drop_duplicates().shape[0])
        ndvi_cols = [c for c in gee_wide.columns if c.startswith('NDVI_DOY_')]
        if len(ndvi_cols) > 0:
            print('NDVI range:', np.nanmin(gee_wide[ndvi_cols].values), 'to', np.nanmax(gee_wide[ndvi_cols].values))
        return gee_wide
    # New annual exports are authoritative; old state-level exports are not mixed in.
    # Do not move the imagery/target year back: only the mask is from year y-1.
    INPUT_AUDIT = []
    PERIOD_SIGNATURES = {}
    MASK_AVAILABLE = {}


    def export_name(path):
        stem = Path(path).stem
        stem = re.sub(r'^Copy of\s+', '', stem, flags=re.I)
        stem = re.sub(r'\s*\(\d+\)$', '', stem)
        return stem.upper()


    def parse_export(path):
        name = export_name(path)
        match = re.fullmatch(r'CORN_MODIS_SAME_YEAR_(20\d{2})', name)
        if match:
            return int(match[1]), 'FINAL_CDL', None
        match = re.fullmatch(r'CORN_MODIS_(20\d{2})_(PREVIOUS_CDL|FINAL_CDL)', name)
        if match:
            return int(match[1]), match[2], None
        match = re.fullmatch(r'CORN_MODIS_(20\d{2})_(CLEAN_REBUILT|STUDY|PUBLISHED|PUBLISHED_ICDL|AUTHORS|OUR)_(JUNE|JULY|AUGUST)', name)
        if match:
            family = {'OUR': 'CLEAN_REBUILT', 'PUBLISHED': 'STUDY', 'PUBLISHED_ICDL': 'STUDY', 'AUTHORS': 'STUDY'}.get(match[2], match[2])
            return int(match[1]), family, match[3]
        return None


    def unique_export_files(paths):
        """Never silently choose between different exports with the same scenario key."""
        result = {}
        for path in sorted(paths):
            key = parse_export(path)
            if key is None:
                if export_name(path).startswith('CORN_MODIS'):
                    warnings.warn(f'Unrecognized/unsupported MODIS filename: {path}. It will NOT be loaded; '
                                  'use annual filenames and full JUNE/JULY/AUGUST names.')
                continue
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if key in result:
                old = result[key]
                if hashlib.sha256(Path(old).read_bytes()).hexdigest() != digest:
                    raise ValueError(f'Conflicting exports for {key}:\n{old}\n{path}\n'
                                     'Keep only the intended current export in the input folder.')
                print('Ignoring identical duplicate:', path)
            else:
                result[key] = path
        return result


    def audit_modis(path, key):
        """Validate supplied timing metadata; missing metadata is never called verified."""
        data = pd.read_csv(path, low_memory=False)
        data.columns = data.columns.str.strip()
        year, family, month = key
        if month is not None and 'mask_month' in data:
            if not data.mask_month.astype('string').str.strip().str.upper().eq(month).fillna(False).all():
                raise ValueError(f'{path}: mask_month disagrees with the renamed filename.')
        if not {'date', 'year'}.issubset(data.columns):
            raise ValueError(f'{path}: expected date and year columns from the GEE exporter.')
        dates = utc_naive(data['date'])
        years = pd.to_numeric(data['year'], errors='coerce')
        if dates.isna().any() or not (years.eq(year) & dates.dt.year.eq(year)).all():
            raise ValueError(f'{path}: filename, year column and observation dates disagree.')
        if 'GEOID' not in data and 'FIPS' not in data:
            raise ValueError(f'{path}: missing GEOID/FIPS county column.')
        required_veg = {'NDVI': 'CS_NDVI', 'EVI_scaled': 'CS_EVI', 'EVI2': 'CS_EVI2',
                        'NDMI': 'CS_NDMI', 'NDWI': 'CS_NDWI', 'NIRv': 'CS_NIRv', 'GCI': 'CS_GCI'}
        missing = [v for v, alias in required_veg.items() if v not in data and alias not in data]
        if missing:
            raise ValueError(f'{path}: missing vegetation columns: {missing}')
        veg_columns = [c for c in VEG_INDICES if c in data]
        veg_columns += [c for c in required_veg.values() if c in data]
        usable = data[veg_columns].apply(pd.to_numeric, errors='coerce').notna().any(axis=1)
        cutoff = dates + pd.Timedelta(days=1)
        if 'forecast_doy' in data:
            if not pd.to_numeric(data.forecast_doy, errors='coerce').eq(dates.dt.dayofyear).all():
                raise ValueError(f'{path}: forecast_doy does not match date.')
        if 'forecast_end_exclusive' in data:
            end = utc_naive(data.forecast_end_exclusive)
            if not end.eq(cutoff).all():
                raise ValueError(f'{path}: forecast boundary does not match date + 1 day.')
        required = {'temporal_policy', 'period_start', 'period_end_exclusive',
                    'latest_observation_date', 'assumed_release_lag_days', 'complete_periods_present'}
        verified = required.issubset(data.columns)
        policy = 'UNVERIFIED'
        if verified:
            policies = data.temporal_policy.dropna().astype(str).unique()
            if len(policies) != 1 or not data.temporal_policy.notna().all():
                raise ValueError(f'{path}: mixed or missing temporal policy.')
            policy = policies[0]
            start = utc_naive(data.period_start)
            end = utc_naive(data.period_end_exclusive)
            latest = utc_naive(data.latest_observation_date)
            lag = pd.to_numeric(data.assumed_release_lag_days, errors='coerce')
            complete = data.complete_periods_present.astype(str).str.lower().isin(['true', '1', '1.0'])
            invalid = (start.isna() | end.isna() | latest.isna() | lag.isna() | (lag < 0)
                       | (start >= end) | (latest >= end) | (latest < start)
                       | (latest > dates) | (end > cutoff)
                       | ((end + pd.to_timedelta(lag, unit='D')) > cutoff) | ~complete)
            if (invalid & usable).any():
                raise ValueError(f'{path}: nonempty vegetation violates completed-period timing metadata.')
            # Each year/checkpoint must represent the same source period in every mask export.
            valid_meta = pd.DataFrame({'period_start': start.loc[usable],
                                       'period_end_exclusive': end.loc[usable],
                                       'assumed_release_lag_days': lag.loc[usable]})
            valid_meta['doy'] = dates.loc[usable].dt.dayofyear
            for doy, group in valid_meta.groupby('doy'):
                signatures = group.drop(columns='doy').astype(str).drop_duplicates()
                if len(signatures) != 1:
                    raise ValueError(f'{path}: inconsistent source windows at DOY {doy}.')
                signature = (policy, str(signatures.iloc[0, 0]), str(signatures.iloc[0, 1]), float(signatures.iloc[0, 2]))
                lookup = (year, int(doy))
                if lookup in PERIOD_SIGNATURES and PERIOD_SIGNATURES[lookup] != signature:
                    raise ValueError(f'{path}: source periods differ across masks at {lookup}. Re-export consistently.')
                PERIOD_SIGNATURES[lookup] = signature
        if 'mask_year' in data and family in ('FINAL_CDL', 'PREVIOUS_CDL'):
            expected = year - (family == 'PREVIOUS_CDL')
            if not pd.to_numeric(data.mask_year, errors='coerce').eq(expected).all():
                raise ValueError(f'{path}: mask_year must be {expected}.')
        available = None
        if 'mask_available_after' in data and family != 'FINAL_CDL':
            values = data.mask_available_after.dropna().astype(str)
            parsed = utc_naive(values)
            if parsed.isna().any():
                raise ValueError(f'{path}: unrecognized operational mask availability date.')
            if len(parsed):
                available = parsed.max()
        MASK_AVAILABLE[key] = available
        INPUT_AUDIT.append(dict(path=path, year=year, family=family, month=month,
                                rows=len(data), counties=data.get('GEOID', data.get('FIPS')).nunique(),
                                temporal_policy=policy, timing_metadata_checked=verified,
                                mask_available_after=str(available),
                                mask_product='|'.join(sorted(data['mask_product'].dropna().astype(str).unique())) if 'mask_product' in data else 'UNRECORDED',
                                mask_asset_ids='|'.join(sorted(data['mask_asset_ids'].dropna().astype(str).unique())) if 'mask_asset_ids' in data else 'UNRECORDED',
                                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()))


    def used_in_final_protocol(path):
        key = parse_export(path)
        if key is None:
            return True  # retain unsupported-filename warnings
        year, family, month = key
        if family == 'FINAL_CDL':
            return year <= max(ARGS.test_years)
        return year in ARGS.test_years
    EXPORT_FILES = unique_export_files([p for p in all_csvs if used_in_final_protocol(p)])
    check_corrected_study_inputs(EXPORT_FILES,ARGS,OUTPUT_DIR_BASE)
    experiment_path=Path(OUTPUT_DIR_BASE)/'corrected_study_experiment.json'
    experiment=dict(source_hashes=stage_signature,test_years=sorted(set(ARGS.test_years)),
                    doys=sorted(set(ARGS.doys)),seed=ARGS.seed,trees=ARGS.trees,jobs=ARGS.jobs,
                    required_our_years=sorted(set(ARGS.require_our_years)),vegetation_scales=VEG_SCALES,
                    small_cohort_threshold=ARGS.small_cohort_threshold,
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if experiment_path.exists() and json.loads(experiment_path.read_text())!=experiment:
        raise ValueError('Inputs/settings changed. Choose a new --output-dir to preserve earlier results.')
    recognized_sources = [dict(year=k[0], family=k[1], month=k[2], path=p) for k, p in EXPORT_FILES.items()]
    pd.DataFrame(recognized_sources).to_csv(Path(OUTPUT_DIR_BASE) / 'recognized_modis_exports.csv', index=False)
    published_sources = [r for r in recognized_sources if r['family'] == 'STUDY']
    print(f'\nPublished ICDL exports recognized: {len(published_sources)}')
    for source in published_sources:
        print(f"  {source['year']} {source['month']}: {Path(source['path']).name}")
    if not published_sources:
        print('WARNING: No published ICDL exports found. Expected Corn_MODIS_YYYY_STUDY_MONTH.csv.')
    same_year_csvs = [p for (y, f, m), p in EXPORT_FILES.items() if f == 'FINAL_CDL']
    previous_csvs = [p for (y, f, m), p in EXPORT_FILES.items() if f == 'PREVIOUS_CDL']
    final_cdl_historical_candidates = []
    if not same_year_csvs or not previous_csvs:
        raise FileNotFoundError('Need annual Corn_MODIS_same_year_YYYY.csv and '
                                'Corn_MODIS_YYYY_PREVIOUS_CDL.csv for evaluation years only.')
    for key, path in EXPORT_FILES.items():
        audit_modis(path, key)
    policies = {r['temporal_policy'] for r in INPUT_AUDIT if r['timing_metadata_checked']}
    if len(policies) > 1:
        raise ValueError(f'Mixed MODIS temporal policies: {policies}. Re-export consistently.')
    TIMING_STATUS = ('METADATA_CHECKED' if all(r['timing_metadata_checked'] for r in INPUT_AUDIT)
                     else 'MISSING_TIMING_METADATA')
    if TIMING_STATUS != 'METADATA_CHECKED':
        print('WARNING: Some inputs have no complete timing metadata. Results are timing-unverified.')
    pd.DataFrame(INPUT_AUDIT).to_csv(Path(OUTPUT_DIR_BASE) / 'input_modis_audit.csv', index=False)
    if ARGS.check_inputs_only:
        print('INPUT CHECK COMPLETE: required files and MODIS metadata checked; no models fitted.')
        return
    experiment_path.write_text(json.dumps(experiment,indent=2))
    previous_gee_wide = build_gee_wide(previous_csvs, label='PREVIOUS-YEAR CDL TEST CONTROL')

    same_year_gee_wide = build_gee_wide(same_year_csvs, label='SAME-YEAR FINAL CDL')
    if same_year_gee_wide.empty:
        raise RuntimeError('No usable SAME-YEAR historical vegetation data were built.')
    print('\n' + '=' * 75)
    print('CANONICAL HISTORICAL VEGETATION')
    print('=' * 75)
    print('Same-year shape:', same_year_gee_wide.shape)
    if len(yield_candidates) == 0:
        raise FileNotFoundError('No yield CSV found.')
    if len(yield_candidates) != 1:
        raise ValueError('Multiple yield inputs found; stage only the intended NASS source:\n' + '\n'.join(yield_candidates))
    yield_file = yield_candidates[0]
    print('Yield file:')
    print(yield_file)
    yield_raw = pd.read_csv(yield_file, low_memory=False)
    yield_raw.columns = [c.strip() for c in yield_raw.columns]
    yield_df = survey_rows(yield_raw)
    yield_df = yield_df[(yield_df['Geo Level'] == 'COUNTY') & (yield_df['Commodity'] == 'CORN') & (yield_df['Data Item'] == 'CORN, GRAIN - YIELD, MEASURED IN BU / ACRE') & (yield_df['Period'] == 'YEAR') & (yield_df['Domain'] == 'TOTAL')].copy()
    yield_df = yield_df[yield_df['State ANSI'].notna() & yield_df['County ANSI'].notna()].copy()
    if 'County' in yield_df:
        yield_df = yield_df[~yield_df['County'].astype(str).str.contains(r'OTHER\s+COUNTIES', case=False, regex=True)].copy()
    state_ansi = pd.to_numeric(yield_df['State ANSI'], errors='coerce')
    county_ansi = pd.to_numeric(yield_df['County ANSI'], errors='coerce')
    yield_df['year'] = pd.to_numeric(yield_df['Year'], errors='coerce')
    yield_df['yield_bu_acre'] = pd.to_numeric(yield_df['Value'].astype(str).str.replace(',', '', regex=False), errors='coerce')
    valid = (state_ansi.between(1, 56) & state_ansi.mod(1).eq(0)
             & county_ansi.between(1, 998) & county_ansi.mod(1).eq(0)
             & yield_df['year'].notna() & yield_df['yield_bu_acre'].notna())
    yield_df = yield_df.loc[valid].copy()
    yield_df['FIPS'] = state_ansi.loc[valid].astype(int).astype(str).str.zfill(2) + county_ansi.loc[valid].astype(int).astype(str).str.zfill(3)
    yield_df['year'] = yield_df['year'].astype(int)
    conflicting_yields = yield_df.groupby(['FIPS', 'year'])['yield_bu_acre'].nunique()
    if (conflicting_yields > 1).any():
        raise ValueError('Conflicting observed yields for the same county-year; resolve the NASS input duplicates.')
    yield_clean_df = yield_df[['FIPS', 'year', 'yield_bu_acre']].drop_duplicates(subset=['FIPS', 'year']).sort_values(['FIPS', 'year']).reset_index(drop=True)
    print('Yield shape:', yield_clean_df.shape)
    print('Years:', yield_clean_df['year'].min(), 'to', yield_clean_df['year'].max())
    print('Counties:', yield_clean_df['FIPS'].nunique())
    TREND_MIN_OBS = 3
    _yield_min_year = int(yield_clean_df['year'].min())
    _yield_max_year = int(yield_clean_df['year'].max())
    _yield_fips = sorted(yield_clean_df['FIPS'].unique())
    _yield_full_index = pd.MultiIndex.from_product([_yield_fips, range(_yield_min_year, _yield_max_year + 1)], names=['FIPS', 'year'])
    yield_features = yield_clean_df.set_index(['FIPS', 'year']).reindex(_yield_full_index).reset_index().sort_values(['FIPS', 'year']).reset_index(drop=True)

    def _build_causal_county_yield_trend(group):
        """
        Build one leakage-safe expected-yield trend value for every calendar year.

        Each row uses only observed yields from STRICTLY EARLIER years in the same
        county.  The regression expands through time; later rows may use more
        history than earlier rows.

        Returns:
            hist_yield_trend
            hist_trend_n_obs
            hist_trend_slope
            hist_trend_intercept
            hist_trend_first_year
            hist_trend_last_year
        """
        g = group.sort_values('year').copy()
        years = pd.to_numeric(g['year'], errors='coerce').to_numpy(dtype=float)
        yields = pd.to_numeric(g['yield_bu_acre'], errors='coerce').to_numpy(dtype=float)
        trend_values = np.full(len(g), np.nan, dtype=float)
        trend_n_obs = np.zeros(len(g), dtype=int)
        trend_slopes = np.full(len(g), np.nan, dtype=float)
        trend_intercepts = np.full(len(g), np.nan, dtype=float)
        trend_first_year = np.full(len(g), np.nan, dtype=float)
        trend_last_year = np.full(len(g), np.nan, dtype=float)
        for i, target_year in enumerate(years):
            if not np.isfinite(target_year):
                continue
            prior_mask = np.isfinite(years) & np.isfinite(yields) & (years < target_year)
            x = years[prior_mask]
            y = yields[prior_mask]
            n_obs = int(len(y))
            trend_n_obs[i] = n_obs
            if n_obs < TREND_MIN_OBS:
                continue
            if np.unique(x).size < 2:
                continue
            x_center = float(np.mean(x))
            x_centered = x - x_center
            try:
                slope, centered_intercept = np.polyfit(x_centered, y, 1)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                continue
            if not (np.isfinite(slope) and np.isfinite(centered_intercept)):
                continue
            trend_value = centered_intercept + slope * (target_year - x_center)
            intercept = centered_intercept - slope * x_center
            if not np.isfinite(trend_value):
                continue
            trend_values[i] = float(trend_value)
            trend_slopes[i] = float(slope)
            trend_intercepts[i] = float(intercept)
            trend_first_year[i] = float(np.min(x))
            trend_last_year[i] = float(np.max(x))
            if not trend_last_year[i] < target_year:
                raise RuntimeError(f'Historical yield trend leakage detected: source year {trend_last_year[i]} is not before target year {target_year}.')
        g['hist_yield_trend'] = trend_values
        g['hist_trend_n_obs'] = trend_n_obs
        g['hist_trend_slope'] = trend_slopes
        g['hist_trend_intercept'] = trend_intercepts
        g['hist_trend_first_year'] = trend_first_year
        g['hist_trend_last_year'] = trend_last_year
        return g
    _trend_parts = []
    for _fips, _group in yield_features.groupby('FIPS', sort=False, dropna=False):
        _built = _build_causal_county_yield_trend(_group.copy())
        _built['FIPS'] = str(_fips).replace('.0', '').zfill(5)
        _trend_parts.append(_built)
    if len(_trend_parts) == 0:
        raise RuntimeError('Historical yield trend builder produced zero county groups.')
    yield_features = pd.concat(_trend_parts, ignore_index=True).sort_values(['FIPS', 'year']).reset_index(drop=True)
    yield_features['yield_anomaly'] = yield_features['yield_bu_acre'] - yield_features['hist_yield_trend']
    _required_trend_cols = {'FIPS', 'year', 'yield_bu_acre', 'hist_yield_trend', 'hist_trend_n_obs', 'hist_trend_slope', 'hist_trend_intercept', 'hist_trend_first_year', 'hist_trend_last_year', 'yield_anomaly'}
    _missing_trend_cols = sorted(_required_trend_cols - set(yield_features.columns))
    if _missing_trend_cols:
        raise RuntimeError('Historical trend schema audit failed. Missing columns: ' + ', '.join(_missing_trend_cols))
    _valid_trend_rows = yield_features[yield_features['hist_yield_trend'].notna()].copy()
    if len(_valid_trend_rows) > 0:
        _leak_mask = _valid_trend_rows['hist_trend_last_year'] >= _valid_trend_rows['year']
        if _leak_mask.any():
            _examples = _valid_trend_rows.loc[_leak_mask, ['FIPS', 'year', 'hist_trend_last_year']].head(20)
            raise RuntimeError(f'Historical yield trend leakage audit failed. Examples:\n{_examples.to_string(index=False)}')
    _missing_calendar_rows = int(yield_features['yield_bu_acre'].isna().sum())
    print('Calendar-complete yield grid:', yield_features.shape)
    print('Missing county-year yield cells retained as NaN:', _missing_calendar_rows)
    print('Historical yield baseline:', 'EXPANDING COUNTY LINEAR TREND')
    print('Minimum prior observed yields:', TREND_MIN_OBS)
    print('Trend-baseline rows available:', int(yield_features['hist_yield_trend'].notna().sum()))
    print('✓ leakage audit passed: every trend uses only years before its target year')
    trend_audit_path = os.path.join(OUTPUT_DIR_BASE, f'CY2_V4_linear_trend_baseline_audit_{VALIDATION_TAG}.csv')
    yield_features[['FIPS', 'year', 'yield_bu_acre', 'hist_yield_trend', 'hist_trend_n_obs', 'hist_trend_slope', 'hist_trend_first_year', 'hist_trend_last_year', 'yield_anomaly']].to_csv(trend_audit_path, index=False)
    print('✓ trend baseline audit saved:', trend_audit_path)

    def prepare_vegetation_dataset(vegetation_df, label):
        df = vegetation_df.copy()
        if 'FIPS' not in df.columns:
            if 'GEOID' in df.columns:
                df = df.rename(columns={'GEOID': 'FIPS'})
            else:
                raise KeyError(f'{label}: no FIPS/GEOID.')
        df = drop_bad_fips(df, 'FIPS', label)
        df['year'] = pd.to_numeric(df['year'], errors='coerce')
        df = df[df['year'].notna()].copy()
        df['year'] = df['year'].astype(int)
        dup = df.duplicated(subset=['FIPS', 'year']).sum()
        if dup > 0:
            raise ValueError(f'{label}: {dup} duplicate county-years.')
        df = df.merge(yield_features[['FIPS', 'year', 'yield_bu_acre', 'hist_yield_trend', 'hist_trend_n_obs', 'hist_trend_slope', 'hist_trend_first_year', 'hist_trend_last_year', 'yield_anomaly']], on=['FIPS', 'year'], how='left', validate='one_to_one')
        print('\n', label)
        print('Shape:', df.shape)
        print('Yield rows:', df['yield_bu_acre'].notna().sum())
        print('hist_yield_trend rows:', df['hist_yield_trend'].notna().sum())
        return df


    def add_vegetation_anomalies(input_df, label):
        df = input_df.copy()
        df = df.sort_values(['FIPS', 'year']).reset_index(drop=True)
        old_anoms = [c for c in df.columns if c.endswith('_anom') and '_DOY_' in c]
        if len(old_anoms) > 0:
            df = df.drop(columns=old_anoms)
        created = []
        for idx in VEG_INDICES:
            raw_cols = [c for c in df.columns if c.startswith(idx + '_DOY_') and (not c.endswith('_anom'))]
            raw_cols = sorted(raw_cols, key=lambda c: int(c.split('_DOY_')[-1]))
            for col in raw_cols:
                historical_mean = df.groupby('FIPS')[col].transform(lambda x: x.shift(1).expanding(min_periods=3).mean())
                anomaly_col = col + '_anom'
                df[anomaly_col] = pd.to_numeric(df[col], errors='coerce') - historical_mean
                created.append(anomaly_col)
        print(label, '| anomaly columns:', len(created))
        return df


    def filter_model_rows(df, label):
        out = df[df['yield_bu_acre'].notna() & df['hist_yield_trend'].notna()].copy()
        out = out.reset_index(drop=True)
        print('\n' + '=' * 75)
        print(label)
        print('=' * 75)
        print('Rows:', f'{len(out):,}')
        print('Counties:', out['FIPS'].nunique())
        print('Years:', sorted(out['year'].unique()))
        return out
    RAW_SOURCE_VARS = ['tmin', 'tmean', 'tmax', 'ppt', 'vpdmin', 'vpdmean', 'vpdmax', 'heat30', 'hot35days', 'drydays']
    RAW_PRISM = ['recent16_tmin', 'recent16_tmean', 'recent16_tmax', 'recent16_ppt', 'recent32_ppt', 'season_ppt', 'recent16_vpdmean', 'recent16_vpdmax', 'season_vpdmean', 'recent16_heat30', 'season_heat30', 'recent16_hot35days', 'season_hot35days', 'recent16_drydays', 'season_drydays']
    BASE_ENV = list(RAW_PRISM)

    def infer_year_from_filename(path):
        matches = re.findall('(20\\d{2})', os.path.basename(path))
        if len(matches) == 0:
            return None
        return int(matches[-1])

    def find_existing_column(columns, candidates):
        lookup = {str(c).lower(): c for c in columns}
        for candidate in candidates:
            if candidate.lower() in lookup:
                return lookup[candidate.lower()]
        return None

    def discover_doys(columns):
        doys = set()
        for col in columns:
            match = re.search('_DOY_(\\d+)$', str(col), flags=re.IGNORECASE)
            if match:
                doys.add(int(match.group(1)))
        return sorted(doys)

    def find_doy_column(columns, prefix, doy):
        lookup = {str(c).lower(): c for c in columns}
        candidates = [f'{prefix}_DOY_{doy}', f'{prefix}_DOY_{doy:03d}']
        for candidate in candidates:
            if candidate.lower() in lookup:
                return lookup[candidate.lower()]
        return None
    if len(prism_csvs) == 0:
        raise FileNotFoundError('No PRISM weather files found.')
    prism_parts = []
    for path in prism_csvs:
        print('Loading PRISM:', os.path.basename(path))
        wide = pd.read_csv(path, low_memory=False)
        wide.columns = [str(c).strip() for c in wide.columns]
        fips_col = find_existing_column(wide.columns, ['FIPS', 'GEOID'])
        if fips_col is None:
            raise KeyError('No FIPS/GEOID found in ' + os.path.basename(path))
        wide['FIPS'] = wide[fips_col]
        wide = drop_bad_fips(wide, 'FIPS', str(path))
        year_col = find_existing_column(wide.columns, ['year', 'YEAR', 'Year'])
        if year_col is not None:
            wide['year'] = pd.to_numeric(wide[year_col], errors='coerce')
        else:
            file_year = infer_year_from_filename(path)
            if file_year is None:
                raise ValueError('Could not determine year for ' + os.path.basename(path))
            wide['year'] = file_year
        doys = discover_doys(wide.columns)
        expected_doys = list(CHECKPOINTS)
        if doys != expected_doys:
            raise ValueError(f'{path}: PRISM requires the complete 16-day checkpoint grid {expected_doys}; got {doys}. '
                             'Seasonal sums assume non-overlapping 16-day totals, not cumulative totals.')
        if len(doys) == 0:
            raise ValueError('No *_DOY_* columns found in ' + os.path.basename(path))
        print('  DOYs:', doys)
        first_doy = doys[0]
        missing_raw = []
        for variable in RAW_SOURCE_VARS:
            found = find_doy_column(wide.columns, variable, first_doy)
            if found is None:
                missing_raw.append(variable)
        if len(missing_raw) > 0:
            raise KeyError('Missing raw PRISM variables in ' + os.path.basename(path) + ':\n' + str(missing_raw))
        for doy in doys:
            missing = [v for v in RAW_SOURCE_VARS if find_doy_column(wide.columns, v, doy) is None]
            if missing:
                raise ValueError(f'{path}: missing PRISM variables at DOY {doy}: {missing}')
            part = pd.DataFrame({'FIPS': wide['FIPS'].values, 'year': wide['year'].values, 'DOY': doy})
            for variable in RAW_SOURCE_VARS:
                source_col = find_doy_column(wide.columns, variable, doy)
                if source_col is None:
                    part[variable] = np.nan
                else:
                    part[variable] = pd.to_numeric(wide[source_col], errors='coerce').values
            prism_parts.append(part)
    environment_raw = pd.concat(prism_parts, ignore_index=True)
    environment_raw['year'] = pd.to_numeric(environment_raw['year'], errors='coerce')
    environment_raw['DOY'] = pd.to_numeric(environment_raw['DOY'], errors='coerce')
    environment_raw = environment_raw[environment_raw['year'].notna() & environment_raw['DOY'].notna()].copy()
    environment_raw['year'] = environment_raw['year'].astype(int)
    environment_raw['DOY'] = environment_raw['DOY'].astype(int)
    duplicate_count = environment_raw.duplicated(subset=['FIPS', 'year', 'DOY'], keep=False).sum()
    print('\nDuplicate FIPS-year-DOY weather rows:', duplicate_count)
    if duplicate_count > 0:
        duplicate_weather_examples = environment_raw.loc[environment_raw.duplicated(subset=['FIPS', 'year', 'DOY'], keep=False), ['FIPS', 'year', 'DOY']].drop_duplicates().head(20)
        raise ValueError(f'Duplicate FIPS-year-DOY PRISM rows detected. The audited workflow will NOT silently average potentially different weather products. Remove overlapping PRISM inputs. First duplicate keys:\n{duplicate_weather_examples.to_string(index=False)}')
    environment_raw = environment_raw.sort_values(['FIPS', 'year', 'DOY']).reset_index(drop=True)
    environment = environment_raw[['FIPS', 'year', 'DOY']].copy()
    environment['recent16_tmin'] = environment_raw['tmin']
    environment['recent16_tmean'] = environment_raw['tmean']
    environment['recent16_tmax'] = environment_raw['tmax']
    environment['recent16_ppt'] = environment_raw['ppt']
    environment['recent16_vpdmean'] = environment_raw['vpdmean']
    environment['recent16_vpdmax'] = environment_raw['vpdmax']
    environment['recent16_heat30'] = environment_raw['heat30']
    environment['recent16_hot35days'] = environment_raw['hot35days']
    environment['recent16_drydays'] = environment_raw['drydays']
    environment['recent32_ppt'] = environment_raw.groupby(['FIPS', 'year'])['ppt'].transform(lambda x: x.rolling(2, min_periods=1).sum())
    environment['season_ppt'] = environment_raw.groupby(['FIPS', 'year'])['ppt'].cumsum()
    environment['season_vpdmean'] = environment_raw.groupby(['FIPS', 'year'])['vpdmean'].transform(lambda x: x.expanding(min_periods=1).mean())
    environment['season_heat30'] = environment_raw.groupby(['FIPS', 'year'])['heat30'].cumsum()
    environment['season_hot35days'] = environment_raw.groupby(['FIPS', 'year'])['hot35days'].cumsum()
    environment['season_drydays'] = environment_raw.groupby(['FIPS', 'year'])['drydays'].cumsum()

    def _normalized_basename(path):
        name = os.path.basename(path)
        stem, ext = os.path.splitext(name)
        stem = re.sub('\\s*\\(\\d+\\)$', '', stem)
        return (stem + ext).lower()

    def find_named_input(target_name):
        target = target_name.lower()
        matches = [p for p in all_csvs if _normalized_basename(p) == target]
        if len(matches) == 0:
            return None
        return strict_unique_files(matches, target_name)[0]
    AWC_PATH = find_named_input('CornBelt_SoilGrids_AWC.csv')
    SOC_CEC_PATH = find_named_input('CornBelt_SoilGrids_SOC_CEC.csv')
    if AWC_PATH is None:
        raise FileNotFoundError('FINAL MODEL requires CornBelt_SoilGrids_AWC.csv, but it was not found under --input-dir / staged ZIP inputs.')
    if SOC_CEC_PATH is None:
        raise FileNotFoundError('FINAL MODEL requires CornBelt_SoilGrids_SOC_CEC.csv for CEC, but it was not found under --input-dir / staged ZIP inputs.')
    print('\nFinal-model AWC file:', AWC_PATH)
    print('Final-model CEC file:', SOC_CEC_PATH)
    awc = pd.read_csv(AWC_PATH, low_memory=False)
    awc.columns = [str(c).strip() for c in awc.columns]
    if 'FIPS' not in awc.columns:
        if 'GEOID' in awc.columns:
            awc = awc.rename(columns={'GEOID': 'FIPS'})
        else:
            raise KeyError('AWC file has no FIPS/GEOID column.')
    awc = drop_bad_fips(awc, 'FIPS', AWC_PATH)
    awc_dup = int(awc['FIPS'].duplicated().sum())
    if awc_dup > 0:
        raise RuntimeError(f'AWC file contains {awc_dup} duplicate FIPS rows. Audited final workflow refuses to silently drop duplicates.')
    for col in ['AWC_0_100_mm_crop', 'AWC_0_100_mm_all']:
        if col not in awc.columns:
            raise KeyError(f'AWC file missing required column: {col}')
        awc[col] = pd.to_numeric(awc[col], errors='coerce')
    awc['AWC100'] = awc['AWC_0_100_mm_crop'].fillna(awc['AWC_0_100_mm_all'])
    awc_small = awc[['FIPS', 'AWC100']].copy()
    if awc_small['AWC100'].notna().sum() == 0:
        raise RuntimeError('AWC100 is entirely missing after crop/all fallback.')
    print('AWC100 audit | counties=', awc_small['FIPS'].nunique(), '| non-missing=', int(awc_small['AWC100'].notna().sum()), '| range=', (float(awc_small['AWC100'].min()), float(awc_small['AWC100'].max())))
    soil = pd.read_csv(SOC_CEC_PATH, low_memory=False)
    soil.columns = [str(c).strip() for c in soil.columns]
    if 'FIPS' not in soil.columns:
        if 'GEOID' in soil.columns:
            soil = soil.rename(columns={'GEOID': 'FIPS'})
        else:
            raise KeyError('SOC/CEC file has no FIPS/GEOID column.')
    soil = drop_bad_fips(soil, 'FIPS', SOC_CEC_PATH)
    soil_dup = int(soil['FIPS'].duplicated().sum())
    if soil_dup > 0:
        raise RuntimeError(f'SOC/CEC file contains {soil_dup} duplicate FIPS rows. Audited final workflow refuses to silently drop duplicates.')
    CEC_SOURCE_COLS = sorted([c for c in soil.columns if str(c).upper().startswith('CEC_')])
    if len(CEC_SOURCE_COLS) == 0:
        raise RuntimeError('No CEC_* columns were found in CornBelt_SoilGrids_SOC_CEC.csv.')
    if len(CEC_SOURCE_COLS) != 20:
        raise RuntimeError(f'FINAL MODEL was selected using exactly 20 raw CEC_* features, but the current file exposes {len(CEC_SOURCE_COLS)}. Detected columns: {CEC_SOURCE_COLS}')
    for col in CEC_SOURCE_COLS:
        soil[col] = pd.to_numeric(soil[col], errors='coerce')
    cec_small = soil[['FIPS'] + CEC_SOURCE_COLS].copy()
    print('CEC audit | counties=', cec_small['FIPS'].nunique(), '| raw CEC features=', len(CEC_SOURCE_COLS))
    environment = environment.merge(awc_small, on='FIPS', how='left', validate='many_to_one')
    environment = environment.merge(cec_small, on='FIPS', how='left', validate='many_to_one')
    static_join_duplicates = int(environment.duplicated(subset=['FIPS', 'year', 'DOY']).sum())
    if static_join_duplicates > 0:
        raise RuntimeError(f'Static soil joins created duplicate FIPS-year-DOY rows: {static_join_duplicates}')
    BASE_ENV = list(RAW_PRISM) + ['AWC100'] + list(CEC_SOURCE_COLS)
    EXPECTED_BASE_ENV_COUNT = 36
    if len(BASE_ENV) != EXPECTED_BASE_ENV_COUNT:
        raise RuntimeError(f'FINAL BASE_ENV must contain {EXPECTED_BASE_ENV_COUNT} predictors (15 PRISM + 1 AWC100 + 20 CEC); got {len(BASE_ENV)}.')
    fully_missing_final_environment = [c for c in BASE_ENV if environment[c].isna().all()]
    if len(fully_missing_final_environment) > 0:
        raise RuntimeError(f'Final environmental feature(s) are completely missing after the static joins: {fully_missing_final_environment}')
    print('\n' + '=' * 75)
    print('FINAL PRODUCTION ENVIRONMENT POLICY')
    print('=' * 75)
    print('Raw compact PRISM :', len(RAW_PRISM))
    print('AWC100            : 1')
    print('Raw CEC features  :', len(CEC_SOURCE_COLS))
    print('TOTAL BASE_ENV    :', len(BASE_ENV))
    print('Weather anomalies : EXCLUDED')
    print('AWC interactions  : EXCLUDED')
    print('SOC               : EXCLUDED')
    print('LST               : EXCLUDED')
    print('=' * 75)
    print('\n' + '=' * 75)
    print('CANONICAL COMPACT PRISM WEATHER READY')
    print('=' * 75)
    print('Environment shape:', environment.shape)
    print('Counties:', environment['FIPS'].nunique())
    print('Years:', environment['year'].min(), 'to', environment['year'].max())
    print('DOYs:', sorted(environment['DOY'].unique()))
    print('BASE_ENV predictors:', len(BASE_ENV))
    if len(BASE_ENV) != EXPECTED_BASE_ENV_COUNT:
        raise RuntimeError('Canonical final BASE_ENV feature count changed unexpectedly.')
    print('✓ BASE_ENV = 15 raw PRISM + AWC100 + 20 raw CEC predictors')
    print('\nMissing compact PRISM values:')
    print(environment[BASE_ENV].isna().sum())
    display(environment.head(10))

    def build_features(df_sub, doy_cut):
        feature_list = []

        def get_doy(column):
            value = column.split('_DOY_')[-1].replace('_anom', '')
            return int(value)

        def interpolate_matrix(matrix, doys):
            """Interpolate only gaps bracketed by real observations.

            np.interp normally clamps missing tails to the nearest observed value.
            That silently fabricates early/late-season vegetation. Here, leading
            and trailing gaps remain NaN and are handled later by the existing
            training-only imputation policy.
            """
            X = np.asarray(matrix, dtype=float).copy()
            doys = np.asarray(doys, dtype=float)
            output = np.full_like(X, np.nan, dtype=float)
            for i in range(X.shape[0]):
                row = X[i]
                good = np.isfinite(row)
                n_good = int(good.sum())
                if n_good == 0:
                    continue
                if n_good == 1:
                    output[i, good] = row[good]
                    continue
                x_good = doys[good]
                y_good = row[good]
                if np.unique(x_good).size < 2:
                    output[i, good] = row[good]
                    continue
                inside = (doys >= np.min(x_good)) & (doys <= np.max(x_good))
                output[i, inside] = np.interp(doys[inside], x_good, y_good)
            return output

        def row_auc(values, doys):
            good = np.isfinite(values)
            if good.sum() < 2:
                return np.nan
            x = doys[good]
            y = values[good]
            if hasattr(np, 'trapezoid'):
                return np.trapezoid(y, x)
            return np.trapz(y, x)

        def row_peak_doy(values, doys):
            good = np.isfinite(values)
            if good.sum() == 0:
                return np.nan
            y = values[good]
            x = doys[good]
            return x[np.argmax(y)]

        def row_slope(values, doys):
            good = np.isfinite(values)
            if good.sum() < 2:
                return np.nan
            x_good = doys[good]
            y_good = values[good]
            if np.unique(x_good).size < 2:
                return np.nan
            try:
                return np.polyfit(x_good, y_good, 1)[0]
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return np.nan
        for idx in VEG_INDICES:
            raw_cols = [c for c in df_sub.columns if c.startswith(idx + '_DOY_') and (not c.endswith('_anom'))]
            raw_cols = [c for c in raw_cols if get_doy(c) <= doy_cut]
            raw_cols = sorted(raw_cols, key=get_doy)
            if len(raw_cols) > 0:
                raw_doys = np.array([get_doy(c) for c in raw_cols], dtype=float)
                raw_matrix = df_sub[raw_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
                X = interpolate_matrix(raw_matrix, raw_doys)
                feature_list.append(pd.DataFrame(X, index=df_sub.index, columns=raw_cols))
                feat = pd.DataFrame(index=df_sub.index)
                Xdf = pd.DataFrame(X, index=df_sub.index)
                feat[f'{idx}_mean'] = Xdf.mean(axis=1)
                feat[f'{idx}_max'] = Xdf.max(axis=1)
                feat[f'{idx}_min'] = Xdf.min(axis=1)
                feat[f'{idx}_std'] = Xdf.std(axis=1, ddof=0)
                feat[f'{idx}_last'] = X[:, -1]
                feat[f'{idx}_auc'] = [row_auc(row, raw_doys) for row in X]
                feat[f'{idx}_peak_doy'] = [row_peak_doy(row, raw_doys) for row in X]
                if X.shape[1] >= 3:
                    feat[f'{idx}_early_mean'] = pd.DataFrame(X[:, :3], index=df_sub.index).mean(axis=1)
                if X.shape[1] >= 2:
                    delta_doy = raw_doys[-1] - raw_doys[-2]
                    if delta_doy > 0:
                        feat[f'{idx}_slope_last'] = (X[:, -1] - X[:, -2]) / delta_doy
                green_mask = (raw_doys >= 60) & (raw_doys <= 120)
                green_doys = raw_doys[green_mask]
                green_X = X[:, green_mask]
                if len(green_doys) >= 2:
                    feat[f'{idx}_greenup_rate'] = [row_slope(row, green_doys) for row in green_X]
                feature_list.append(feat)
            anom_cols = [c for c in df_sub.columns if c.startswith(idx + '_DOY_') and c.endswith('_anom')]
            anom_cols = [c for c in anom_cols if get_doy(c) <= doy_cut]
            anom_cols = sorted(anom_cols, key=get_doy)
            if len(anom_cols) > 0:
                anom_doys = np.array([get_doy(c) for c in anom_cols], dtype=float)
                raw_anom = df_sub[anom_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
                X_anom = interpolate_matrix(raw_anom, anom_doys)
                feat_anom = pd.DataFrame(index=df_sub.index)
                Adf = pd.DataFrame(X_anom, index=df_sub.index)
                feat_anom[f'{idx}_anom_mean'] = Adf.mean(axis=1)
                feat_anom[f'{idx}_anom_max'] = Adf.max(axis=1)
                feat_anom[f'{idx}_anom_min'] = Adf.min(axis=1)
                feat_anom[f'{idx}_anom_last'] = X_anom[:, -1]
                if X_anom.shape[1] >= 2:
                    delta_doy = anom_doys[-1] - anom_doys[-2]
                    if delta_doy > 0:
                        feat_anom[f'{idx}_anom_slope_last'] = (X_anom[:, -1] - X_anom[:, -2]) / delta_doy
                feature_list.append(feat_anom)
        if len(feature_list) == 0:
            return pd.DataFrame(index=df_sub.index)
        features = pd.concat(feature_list, axis=1)
        features = features.loc[:, ~features.columns.duplicated()]
        features = features.replace([np.inf, -np.inf], np.nan)
        return features
    print('✓ build_features() ready')
    environment['FIPS'] = clean_fips(environment['FIPS'])
    env_indexed = environment.set_index(['FIPS', 'year', 'DOY']).sort_index()

    def get_environment(rows, doy):
        """Return final PRISM + AWC100 + CEC features and fail loudly on key misalignment."""
        keys = pd.MultiIndex.from_arrays([rows['FIPS'].astype(str), rows['year'].astype(int), np.full(len(rows), int(doy))], names=['FIPS', 'year', 'DOY'])
        X = env_indexed.reindex(keys)[BASE_ENV].copy()
        X.index = rows.index
        if len(X) == 0:
            raise RuntimeError(f'DOY {doy}: PRISM lookup returned zero rows.')
        fully_missing_features = X.columns[X.isna().all(axis=0)].tolist()
        if fully_missing_features:
            raise RuntimeError(f'DOY {doy}: PRISM feature(s) are completely missing after key lookup: {fully_missing_features}. Check FIPS/year/DOY alignment and source files.')
        fully_missing_rows = X.isna().all(axis=1)
        n_fully_missing_rows = int(fully_missing_rows.sum())
        if n_fully_missing_rows > 0:
            examples = rows.loc[fully_missing_rows, ['FIPS', 'year']].head(10)
            raise RuntimeError(f'DOY {doy}: {n_fully_missing_rows} requested county-year rows have NO PRISM features. Example keys:\n{examples.to_string(index=False)}')
        overall_coverage = float(X.notna().mean().mean())
        if overall_coverage < 0.99:
            warnings.warn(f'DOY {doy}: PRISM cell coverage is {overall_coverage:.2%}. Scattered missing values will use training-only median imputation.')
        return X
    print('✓ environment lookup ready')
    LEAKAGE_COLS = ['yield_bu_acre', 'yield_filled', 'yield_anomaly', 'target', 'yield']

    def make_model(seed):
        from xgboost import XGBRegressor
        params = dict(XGB_PARAMS)
        params['random_state'] = seed
        return XGBRegressor(**params)
    print('✓ V5 XGBoost model ready')

    # ============================================================
    # SAME-YEAR-CDL TRAINING WITH MATCHED TEST SCENARIOS
    # ============================================================
    DOYS = sorted(set(ARGS.doys))
    TEST_YEARS = sorted(set(ARGS.test_years))
    GRID = list(CHECKPOINTS)
    XGB_PARAMS['n_estimators'] = ARGS.trees
    XGB_PARAMS['n_jobs'] = ARGS.jobs
    OUT = Path(OUTPUT_DIR_BASE)
    FIG = OUT / 'figures'
    IMP = OUT / 'feature_importance'
    FIG.mkdir(exist_ok=True)
    IMP.mkdir(exist_ok=True)
    RAW_COLS = [f'{v}_DOY_{d}' for v in VEG_INDICES for d in GRID]
    KEYS = ['FIPS', 'year']


    def canonical_wide(wide):
        result = wide.rename(columns={'GEOID': 'FIPS'}).copy()
        result = drop_bad_fips(result, 'FIPS', 'MODIS wide table')
        result['year'] = pd.to_numeric(result['year'], errors='raise').astype(int)
        if result.duplicated(KEYS).any():
            raise ValueError('Duplicate vegetation county-years.')
        # Give every inference mask the same potential DOY grid, including missing data.
        return result.reindex(columns=KEYS + RAW_COLS).sort_values(KEYS).reset_index(drop=True)


    raw_histories = {'PREVIOUS_CDL': canonical_wide(previous_gee_wide),
                     'SAME_YEAR_CDL': canonical_wide(same_year_gee_wide)}
    history = raw_histories['SAME_YEAR_CDL']
    pd.DataFrame([dict(training_mask='SAME_YEAR_CDL', year=year, county_years=len(group))
                  for year, group in history.groupby('year')]).to_csv(OUT / 'history_coverage.csv', index=False)
    if history.empty:
        raise ValueError('No same-year-CDL training history.')
    matched_histories = {'SAME_YEAR_CDL': history}
    training_tables = {'SAME_YEAR_CDL': add_vegetation_anomalies(
        prepare_vegetation_dataset(history, 'SAME_YEAR_CDL'), 'SAME_YEAR_CDL')}
    history[KEYS].to_csv(OUT / 'matched_history_county_years.csv', index=False)


    def prepare_test(raw, year, training_mask):
        """Test-mask observations minus PRIOR history of the TRAINING mask."""
        test = prepare_vegetation_dataset(raw, 'TEST ' + training_mask)
        if not test['year'].eq(year).all():
            raise ValueError('Test rows contain an unexpected year.')
        history = matched_histories[training_mask]
        history = history.loc[history.year < year]
        means = history.groupby('FIPS')[RAW_COLS].mean()
        counts = history.groupby('FIPS')[RAW_COLS].count()
        means = means.where(counts >= 3)  # match training expanding(min_periods=3)
        aligned = means.reindex(test.FIPS).to_numpy()
        anomalies = pd.DataFrame(test[RAW_COLS].to_numpy() - aligned,
                                 columns=[c + '_anom' for c in RAW_COLS], index=test.index)
        return pd.concat([test, anomalies], axis=1)


    def eligible_rows(rows, doy):
        """Require real vegetation, observed target, prior-yield baseline and weather keys."""
        columns = [c for c in RAW_COLS if int(c.rsplit('_', 1)[-1]) <= doy]
        valid = (np.isfinite(rows[columns]).any(axis=1)
                 & np.isfinite(rows['yield_bu_acre']) & np.isfinite(rows['hist_yield_trend'])
                 & np.isfinite(rows['yield_anomaly']))
        keys = pd.MultiIndex.from_arrays([rows.FIPS, rows.year, np.full(len(rows), doy)],
                                         names=['FIPS', 'year', 'DOY'])
        weather = env_indexed.reindex(keys)[RAW_PRISM]
        valid &= np.isfinite(weather.to_numpy()).any(axis=1)
        result = rows.loc[valid].copy()
        if not (result.hist_trend_last_year < result.year).all():
            raise ValueError('Historical yield baseline includes a current/future yield.')
        return result


    def feature_matrix(rows, doy):
        veg = build_features(rows, doy)
        weather = get_environment(rows, doy)
        matrix = pd.concat([veg, weather], axis=1)
        matrix['hist_yield_trend'] = rows.hist_yield_trend.to_numpy()
        matrix['year'] = rows.year.astype(float).to_numpy()
        matrix = matrix.drop(columns=LEAKAGE_COLS, errors='ignore')
        matrix = matrix.select_dtypes(include=[np.number, 'bool']).replace([np.inf, -np.inf], np.nan)
        if matrix.columns.duplicated().any():
            raise ValueError('Duplicate model features.')
        return matrix


    def permitted_mask(year, family, month, doy):
        forecast = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=doy - 1)
        if month:
            earliest = pd.Timestamp(year, {'JUNE': 7, 'JULY': 8, 'AUGUST': 9}[month], 1)
        else:
            earliest = pd.Timestamp(year, 1, 1)
        recorded = MASK_AVAILABLE.get((year, family, month))
        if recorded is not None:
            earliest = max(earliest, utc_naive(recorded))
        return forecast >= earliest


    SCENARIO_CACHE = {}
    SKIPPED = []


    def test_scenarios(year, doy):
        result = {}
        for name, source in [('PREVIOUS_CDL', 'PREVIOUS_CDL'), ('FINAL_CDL', 'SAME_YEAR_CDL')]:
            raw = raw_histories[source].loc[raw_histories[source].year == year].copy()
            if raw.empty:
                raise ValueError(f'Missing {name} export for evaluation year {year}.')
            if name == 'PREVIOUS_CDL' and not permitted_mask(year, name, None, doy):
                raise ValueError(f'Previous-year mask is not available at {year} DOY {doy}.')
            result[name] = raw
        month = month_for_checkpoint(doy)
        for family in ['CLEAN_REBUILT', 'STUDY']:
            if month is None:
                SKIPPED.append(dict(year=year, doy=doy, scenario=family, reason=EARLY_ICDL_STATUS))
                continue
            key = (year, family, month)
            if key not in EXPORT_FILES:
                SKIPPED.append(dict(year=year, doy=doy, scenario=family, reason=f'No {month} export'))
                continue
            if not permitted_mask(year, family, month, doy):
                SKIPPED.append(dict(year=year, doy=doy, scenario=family, reason='Mask not available yet'))
                continue
            if key not in SCENARIO_CACHE:
                SCENARIO_CACHE[key] = canonical_wide(build_gee_wide([EXPORT_FILES[key]], label=str(key)))
            result[family] = SCENARIO_CACHE[key]
        return result


    def feature_group(name):
        if name == 'hist_yield_trend':
            return 'Historical yield trend'
        if name == 'year':
            return 'Calendar year'
        if name in RAW_PRISM:
            return 'PRISM weather'
        if name == 'AWC100':
            return 'Soil AWC100'
        if name.upper().startswith('CEC_'):
            return 'Soil CEC'
        if '_anom_' in name or name.endswith('_anom'):
            return 'Vegetation anomalies'
        return 'Vegetation raw and seasonal'


    def bar_plot(series, title, path, xlabel, top=20):
        series = series.sort_values(ascending=False).head(top).sort_values()
        fig, ax = plt.subplots(figsize=(10, max(4, len(series) * .3 + 1)))
        ax.barh(series.index, series.values, color='#2a7893')
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', alpha=.2)
        fig.tight_layout()
        save_figure(fig, path, dpi=170)
        plt.close(fig)


    IMPORTANCE_ROWS = []


    def save_importance(model, columns, training_mask, year, doy):
        # TOTAL GAIN sums loss reduction across splits. Zero-use features are retained.
        scores = model.get_booster().get_score(importance_type='total_gain')
        values = pd.Series({c: float(scores.get(c, scores.get(f'f{i}', 0.0))) for i, c in enumerate(columns)})
        total = values.sum()
        share = values / total if total > 0 else values * 0
        for name in columns:
            IMPORTANCE_ROWS.append(dict(training_mask=training_mask, year=year, doy=doy,
                                        feature=name, group=feature_group(name),
                                        total_gain=values[name], gain_share=share[name]))
        prefix = f'{training_mask}_{year}_DOY{doy}'
        bar_plot(100 * share, f'{training_mask}: {year}, DOY {doy} — top training features',
                 IMP / f'{prefix}_top_features.png', 'Share of total training split gain (%)')
        groups = share.groupby(share.index.map(feature_group)).sum()
        bar_plot(100 * groups, f'{training_mask}: {year}, DOY {doy} — feature groups',
                 IMP / f'{prefix}_feature_groups.png', 'Share of total training split gain (%)')


    METRICS = []
    PREDICTIONS = []
    TRAIN_AUDIT = []
    COHORT_AUDIT = []
    FEATURE_AUDIT = []

    def write_progress():
        pd.DataFrame(METRICS).to_csv(OUT / 'model_comparison_metrics.csv', index=False)
        if PREDICTIONS:
            pd.concat(PREDICTIONS, ignore_index=True).to_csv(OUT / 'county_predictions.csv', index=False)
        pd.DataFrame(TRAIN_AUDIT).to_csv(OUT / 'training_audit.csv', index=False)
        pd.DataFrame(COHORT_AUDIT).to_csv(OUT / 'test_cohort_audit.csv', index=False)
        pd.DataFrame(FEATURE_AUDIT).to_csv(OUT / 'feature_schema_and_training_medians.csv', index=False)
        pd.DataFrame(IMPORTANCE_ROWS).to_csv(IMP / 'feature_importance.csv', index=False)
        pd.DataFrame(SKIPPED, columns=['year', 'doy', 'scenario', 'reason']).to_csv(OUT / 'skipped_scenarios.csv', index=False)


    for year in TEST_YEARS:
        for doy in DOYS:
            print(f'\n===== {year} DOY {doy}: same-year-CDL training and matched test counties =====', flush=True)
            train = {label: eligible_rows(frame.loc[frame.year < year].copy(), doy)
                     for label, frame in training_tables.items()}
            common_train = train['SAME_YEAR_CDL'][KEYS].sort_values(KEYS)
            if common_train.year.nunique() < 3 or len(common_train) < 20:
                raise ValueError(f'{year} DOY {doy}: need >=3 historical training years and >=20 county-years '
                                 'from annual historical same-year-CDL exports.')
            common_train.to_csv(OUT / f'training_cohort_{year}_DOY{doy}.csv', index=False)
            train = {label: common_train.merge(frame, on=KEYS, validate='one_to_one').reset_index(drop=True)
                     for label, frame in train.items()}
            raw_tests = test_scenarios(year, doy)
            prepared = {name: eligible_rows(prepare_test(raw, year, 'SAME_YEAR_CDL'), doy)
                        for name, raw in raw_tests.items()}
            empty_optional = [name for name, rows in prepared.items() if rows.empty and name not in ('PREVIOUS_CDL', 'FINAL_CDL')]
            for name in empty_optional:
                SKIPPED.append(dict(year=year, doy=doy, scenario=name, reason='No usable county rows'))
                del prepared[name]
            required_here = required_icdl_families(year, doy, ARGS)
            if required_here - set(prepared):
                raise ValueError(f'{year} DOY {doy}: required mask has no eligible evaluation rows: '
                                 f'{sorted(required_here-set(prepared))}. Check source coverage and availability metadata.')
            common_test = prepared['PREVIOUS_CDL'][KEYS]
            for rows in prepared.values():
                common_test = common_test.merge(rows[KEYS], on=KEYS, validate='one_to_one')
            common_test = common_test.sort_values(KEYS).reset_index(drop=True)
            if len(common_test) < 2:
                raise ValueError(f'{year} DOY {doy}: fewer than two common test counties across available masks.')
            if len(common_test) < ARGS.small_cohort_threshold:
                warnings.warn(f'{year} DOY {doy}: only {len(common_test)} common test counties; '
                              'metrics are flagged as a small cohort.')
            for name, rows in prepared.items():
                COHORT_AUDIT.append(dict(year=year, doy=doy, scenario=name,
                                         eligible_counties=len(rows), common_counties=len(common_test)))
            common_test.to_csv(OUT / f'test_cohort_{year}_DOY{doy}.csv', index=False)
            matrices = {label: feature_matrix(rows, doy) for label, rows in train.items()}
            # Feature availability is decided using historical same-year-CDL training only.
            columns = [c for c in matrices['SAME_YEAR_CDL'].columns
                       if all(c in x and x[c].notna().any() for x in matrices.values())]
            if not columns:
                raise ValueError('No common usable training features.')
            for label in ['SAME_YEAR_CDL']:
                rows = train[label]
                assert rows.year.max() < year
                matrix = matrices[label][columns]
                medians = matrix.median()
                matrix = matrix.fillna(medians)
                if not np.isfinite(matrix.to_numpy()).all():
                    raise ValueError('Nonfinite training features after training-only imputation.')
                model = make_model(ARGS.seed)
                model.fit(matrix, rows.yield_anomaly.to_numpy())
                save_importance(model, columns, label, year, doy)
                TRAIN_AUDIT.append(dict(training_mask=label, test_year=year, doy=doy, n_train=len(rows),
                                        train_min_year=int(rows.year.min()), train_max_year=int(rows.year.max()),
                                        n_train_years=rows.year.nunique(), n_features=len(columns),
                                        temporal_status=TIMING_STATUS))
                FEATURE_AUDIT.extend(dict(training_mask=label, year=year, doy=doy, feature=c,
                                          training_median=float(medians[c])) for c in columns)
                # Every testing mask uses this one fitted same-year-CDL model.
                names = list(prepared)
                for scenario in names:
                    test = prepared[scenario]
                    test = common_test.merge(test, on=KEYS, validate='one_to_one').reset_index(drop=True)
                    x_test = feature_matrix(test, doy).reindex(columns=columns).fillna(medians)
                    if not np.isfinite(x_test.to_numpy()).all():
                        raise ValueError('Nonfinite test features after training-only imputation.')
                    predicted = model.predict(x_test) + test.hist_yield_trend.to_numpy()
                    actual = test.yield_bu_acre.to_numpy()
                    result = dict(training_mask=label, testing_mask=scenario, year=year, doy=doy,
                                  mask_month=month_for_checkpoint(doy) if scenario in ('CLEAN_REBUILT', 'STUDY') else '',
                                  n_train=len(rows), n_test=len(test), temporal_status=TIMING_STATUS,
                                  **evaluation_metrics(actual, predicted, test.hist_yield_trend.to_numpy(),
                                                       ARGS.small_cohort_threshold))
                    METRICS.append(result)
                    prediction = test[KEYS + ['yield_bu_acre', 'hist_yield_trend']].copy()
                    prediction['predicted_yield'] = predicted
                    prediction['residual'] = actual - predicted
                    prediction['training_mask'] = label
                    prediction['testing_mask'] = scenario
                    prediction['doy'] = doy
                    PREDICTIONS.append(prediction)
                    print(f"{label} -> {scenario}: N={len(test)}, R2={result['r2']:.3f}, RMSE={result['rmse']:.2f}", flush=True)
            write_progress()

    # Retrospective evaluation diagnostic only: freeze counties across selected DOYs.
    # No future cohort information is fed into fitting or feature construction.
    fixed_rows = []
    all_predictions = pd.concat(PREDICTIONS, ignore_index=True)
    for fixed_year, year_rows in all_predictions.groupby('year'):
        county_sets = [set(rows.FIPS) for _, rows in year_rows.groupby('doy')]
        fixed_counties = set.intersection(*county_sets)
        if len(fixed_counties) < 2:
            warnings.warn(f'{fixed_year}: fewer than two counties shared across seasonal checkpoints.')
            continue
        selected = year_rows.loc[year_rows.FIPS.isin(fixed_counties)]
        for (training_mask, testing_mask, checkpoint), rows in selected.groupby(['training_mask', 'testing_mask', 'doy']):
            fixed_rows.append(dict(year=fixed_year, doy=checkpoint, training_mask=training_mask,
                                   testing_mask=testing_mask, n_test=len(rows),
                                   **evaluation_metrics(rows.yield_bu_acre, rows.predicted_yield,
                                                        rows.hist_yield_trend, ARGS.small_cohort_threshold)))
    pd.DataFrame(fixed_rows).to_csv(OUT / 'fixed_season_cohort_metrics.csv', index=False)
    metrics = pd.DataFrame(METRICS)
    plot_comparisons(metrics, pd.DataFrame(COHORT_AUDIT), pd.DataFrame(SKIPPED), OUT)

    write_postfit_summaries(metrics, pd.DataFrame(IMPORTANCE_ROWS), OUT)

    (OUT / 'run_config.json').write_text(json.dumps(dict(
        model_version=MODEL_VERSION, test_years=TEST_YEARS, doys=DOYS, xgb_parameters=XGB_PARAMS,
        seed=ARGS.seed, temporal_status=TIMING_STATUS,
        vegetation_scales=VEG_SCALES, small_cohort_threshold=ARGS.small_cohort_threshold,
        prism_window_assumption='Non-overlapping trailing 16-day windows; daily-window/vintage provenance is not verified by column names.',
        vegetation_grid=GRID, prism_features=RAW_PRISM, soil_features=['AWC100'] + CEC_SOURCE_COLS,
        icdl_checkpoint_month={d: month_for_checkpoint(d) for d in DOYS},
        protocol='Expanding same-year-CDL historical training only; one fit per checkpoint; train-only medians; same fitted model and common test counties across inference masks.',
        interpretation='Final CDL test is a hindsight benchmark, not a guaranteed numerical upper bound. '
        'PRISM is retrospective. Checked timing metadata does not verify actual historical publication dates '
        'or ICDL training-label provenance. June/July/August masks are allowed from July/August/September 1 '
        'or the later declared availability date. Importance is descriptive training total gain, not causal.'
    ), indent=2), encoding='utf-8')
    validate_corrected_study_results(metrics,all_predictions,ARGS,OUT)
    print('\nCOMPLETE:', OUT)
    print('Metrics: model_comparison_metrics.csv | Plots: figures | Importance: feature_importance')
    build_dossier_for_run(OUT, ARGS)


if __name__ == '__main__':
    main()
