"""Regression checks for acquisition, cleaning, market features and splitting."""

from datetime import date, timedelta
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd

from scripts import auto_sales_pipeline as wf


class SourceCacheTests(unittest.TestCase):
    def test_all_api_pages_and_years_are_cached_then_reused_offline(self):
        with TemporaryDirectory() as directory:
            config=wf.settings(directory)
            config['sample_modulus']=1
            source=Path(directory)/'fixture.parquet'
            row={c:'VALUE' for c in wf.RAW_COLUMNS}
            row.update(OPPORTUNITY_START_DATE=date(2020,1,1),STATUS_CHANGE_DATE=date(2020,2,1),
                       DOM_ACTIVE=31,VEHICLE_YEAR=2019.0,FIRST_LISTED_PRICE=10000.0,MILES=1000.0)
            with duckdb.connect() as con:
                con.register('fixture',pd.DataFrame([row]))
                con.sql('SELECT * FROM fixture').write_parquet(str(source))

            @contextmanager
            def local_connection(_config):
                with duckdb.connect() as con:
                    class RemoteFixture:
                        def install_extension(self,*args): pass
                        def load_extension(self,*args): pass
                        def read_parquet(self,paths):
                            if isinstance(paths,list):
                                paths=[str(source) if p.startswith('https:') else p for p in paths]
                            return con.read_parquet(paths)
                        def sql(self,query): return con.sql(query)
                    yield RemoteFixture()

            responses=[{'partition_column':'STATUS_CHANGE_DATE'},
                {'total_pages':2,'download_links':[{'file_name':'2020-01-01--part.parquet','file_size_bytes':100,'link':'https://example.invalid/one'}]},
                {'total_pages':2,'download_links':[{'file_name':'2025-01-01--part.parquet','file_size_bytes':100,'link':'https://example.invalid/two'}]}]
            with patch.object(wf,'local_api_key',return_value='synthetic'), patch.object(wf,'api_json',side_effect=responses) as api, patch.object(wf,'connection',local_connection):
                manifest=wf.sample_source(config,progress=lambda *a,**k:None)
            self.assertEqual(api.call_count,3)
            self.assertTrue(manifest['complete'])
            self.assertEqual(set(manifest['months']),{'2020-01','2025-01'})
            self.assertEqual(sum(item['rows'] for item in manifest['months'].values()),2)
            with patch.object(wf,'api_json',side_effect=AssertionError('network must not be called')):
                reused=wf.sample_source(config,progress=lambda *a,**k:None)
            self.assertEqual(reused,manifest)
            self.assertNotIn('https:',Path(config['cache_dir'],'manifest.json').read_text())


class CleaningTests(unittest.TestCase):
    def test_labels_conflicts_time_and_vin_isolation(self):
        with TemporaryDirectory() as directory:
            config = wf.settings(directory)
            config['price_to_market_above_max'] = 'clip'   # test the clip mode in SQL; 'missing' is checked below
            cache = Path(config['cache_dir'])
            cache.mkdir(parents=True)
            rows = []
            def add(vin, start, dom, **changes):
                start = date.fromisoformat(start)
                row = {c: 'VALUE' for c in wf.RAW_COLUMNS}
                row.update(PSEUDO_VIN=vin, WEBSITE_ID='site', OPPORTUNITY_START_DATE=start,
                    STATUS_CHANGE_DATE=start+timedelta(days=dom or 10), DOM_ACTIVE=dom,
                    COUNTRY='US', INVENTORY_TYPE='Used', VEHICLE_YEAR=2019.0,
                    FIRST_LISTED_PRICE=20000.0, MILES=40000.0)
                row.update(changes)
                rows.append(row)
            add('train-negative','2022-01-01',60)
            rows.append(rows[-1].copy())
            add('train-positive','2022-03-01',61, FIRST_LISTED_PRICE=-1)
            add('validation-negative','2024-02-01',20)
            add('validation-positive','2024-04-01',90)
            add('test-negative','2025-02-01',20)
            add('test-positive','2025-04-01',90)
            add('train-positive','2024-06-01',90)
            add('conflicting','2022-01-01',60)
            add('conflicting','2022-01-01',61)
            add('late-label','2023-10-28',150)
            add('slow-known-by-day-61','2023-10-01',150)
            add('immature','2026-11-20',5)
            add('missing-duration','2022-01-01',None)
            add('negative-duration','2022-01-01',-1)
            add('future-start','2022-01-01',20, STATUS_CHANGE_DATE=date(2021,1,1))
            add('no-site','2022-01-01',20, WEBSITE_ID=None)
            add('new-car','2022-01-01',20, INVENTORY_TYPE='New')
            add('warm-up','2020-03-01',20)                         # before train_start: features have no history
            add('down-payment-price','2022-05-01',20, FIRST_LISTED_PRICE=699.0)
            add('too-cheap','2022-06-01',20, FIRST_LISTED_PRICE=2000.0)        # price_to_market 0.1 below
            add('placeholder-price','2022-06-02',20, FIRST_LISTED_PRICE=99999.0)  # price_to_market 10 below
            add('expensive-trim','2022-06-03',20)                               # price_to_market 10 below
            with duckdb.connect() as con:
                con.register('fixture',pd.DataFrame(rows))
                con.sql('SELECT * FROM fixture').write_parquet(str(cache/'sample.parquet'))
            manifest={'complete':True,'snapshot_status_date':'2026-11-30',
                      'months':{'fixture':{'file':'sample.parquet'}}}
            processed=Path(config['processed_dir'])
            wf.clean_listings(config,manifest)
            first_hash=wf.sha256(processed/'clean_labeled.parquet')
            wf.clean_listings(config,manifest)
            self.assertEqual(wf.sha256(processed/'clean_labeled.parquet'),first_hash)   # rebuild gives the same file
            # no market cache in this test: empty market features, only the split rules are checked
            with duckdb.connect() as con:
                ids=con.read_parquet(str(processed/'clean_labeled.parquet')).select('row_id, PSEUDO_VIN')
                others=[c for c in wf.MARKET_FEATURES + wf.DEALER_FEATURES if c!='price_to_market']
                ids.select("row_id, CASE WHEN PSEUDO_VIN='too-cheap' THEN 0.1 "
                           "WHEN PSEUDO_VIN IN ('placeholder-price','expensive-trim') THEN 10.0 ELSE 1.0 END AS price_to_market, "
                           + ', '.join(f'CAST(NULL AS DOUBLE) AS {c}' for c in others)).write_parquet(
                    str(processed/'market_features.parquet'))
            (processed/'train 2.parquet').write_bytes(b'stray Finder copy')
            self.assertFalse(wf.release_status(config)['current'])
            report = wf.make_splits(config,manifest)
            with duckdb.connect() as con:
                clean=con.read_parquet(str(Path(config['processed_dir'])/'clean_labeled.parquet')).df()
                train=con.read_parquet(str(Path(config['processed_dir'])/'train.parquet')).df()
                validation=con.read_parquet(str(Path(config['processed_dir'])/'validation.parquet')).df()
                test=con.read_parquet(str(Path(config['processed_dir'])/'test.parquet')).df()
            by_vin=clean.set_index('PSEUDO_VIN')
            self.assertEqual(int(by_vin.loc['train-negative','target']),0)
            self.assertEqual(len(clean[clean.PSEUDO_VIN=='train-negative']),1)
            self.assertTrue(pd.isna(clean.loc[(clean.PSEUDO_VIN=='train-positive') & (clean.listing_year==2022),'log_first_price']).all())
            self.assertNotIn('conflicting',set(clean.PSEUDO_VIN))
            self.assertNotIn('late-label',set(train.PSEUDO_VIN))
            self.assertIn('slow-known-by-day-61',set(train.PSEUDO_VIN))
            self.assertNotIn('train-positive',set(validation.PSEUDO_VIN))
            self.assertEqual(set(train.target),{0,1})
            self.assertEqual(set(validation.target),{0,1})
            self.assertEqual(set(test.target),{0,1})
            self.assertEqual(report['VIN_overlap_rows_removed'],1)
            for invalid in ('immature','missing-duration','negative-duration','future-start','no-site','new-car'):
                self.assertNotIn(invalid,set(clean.PSEUDO_VIN))
            self.assertEqual(sum(s['rows_removed'] for s in report['cleaning_audit']),len(rows)-len(clean))
            self.assertTrue(set(wf.MARKET_FEATURES).issubset(train.columns))
            # warm-up rows stay in the clean table but never reach the training set
            self.assertIn('warm-up',set(clean.PSEUDO_VIN))
            self.assertNotIn('warm-up',set(train.PSEUDO_VIN))
            # implausible prices become missing, the row is kept
            by_vin=train.set_index('PSEUDO_VIN')
            self.assertTrue(pd.isna(by_vin.loc['down-payment-price','log_first_price']))
            for vin in ('too-cheap','placeholder-price'):       # data errors: both price features missing
                self.assertTrue(pd.isna(by_vin.loc[vin,'price_to_market']))
                self.assertTrue(pd.isna(by_vin.loc[vin,'log_first_price']))
                self.assertTrue(by_vin.loc[vin,'price_outlier'])
            # very expensive but not a placeholder: ratio clipped to the bound, price kept
            self.assertAlmostEqual(by_vin.loc['expensive-trim','price_to_market'],4.0)
            self.assertAlmostEqual(by_vin.loc['expensive-trim','raw_price_to_market'],10.0)
            self.assertFalse(pd.isna(by_vin.loc['expensive-trim','log_first_price']))
            self.assertFalse(by_vin.loc['expensive-trim','price_outlier'])
            self.assertAlmostEqual(by_vin.loc['train-negative','price_to_market'],1.0)
            self.assertEqual(report['price_rule_counts'],{'too_low_set_missing':1,'too_high_placeholder_set_missing':1,
                                                          'too_high_clipped':1,'price_features_set_missing':2})
            # the pandas version of the rule (used for the sensitivity check) gives the same values
            ratio,log_price=wf.price_rule(train,config)
            pd.testing.assert_series_equal(ratio,train['price_to_market'],check_names=False)
            pd.testing.assert_series_equal(log_price,train['log_first_price'],check_names=False)
            # 'missing' (the default setting) treats every too-high ratio as an error
            self.assertEqual(wf.settings(directory)['price_to_market_above_max'],'missing')
            ratio,log_price=wf.price_rule(train.set_index('PSEUDO_VIN'),config,above='missing')
            self.assertTrue(pd.isna(ratio['expensive-trim']))
            self.assertTrue(pd.isna(log_price['expensive-trim']))
            self.assertAlmostEqual(ratio['train-negative'],1.0)
            # the report has a fixed file list and no local paths
            self.assertEqual(set(report['files']),set(wf.RELEASE_FILES))
            self.assertNotIn('root',report['config'])
            self.assertNotIn(str(Path(directory).resolve()),json.dumps(report))
            self.assertEqual(report['config']['processed_dir'],'./data/processed/chloe_2020_onward')
            # the files are current; a changed setting or file makes them out of date
            self.assertTrue(wf.release_status(config)['current'])
            # release.json lists the data files with checksums and keeps the repository fields
            (cache/'manifest.json').write_text(json.dumps({**manifest,'sampling':wf.sample_signature(config),
                                                            'months':{'fixture':{'file':'sample.parquet','rows':len(rows)}}}))
            (Path(directory)/'data'/'release.json').write_text(json.dumps({'release_id':'v1','intended_visibility':'private'}))
            release=wf.write_release(config,'v2',['train starts in July 2020'])
            paths={f['path'] for f in release['files']}
            self.assertIn('processed/chloe_2020_onward/train.parquet',paths)
            self.assertIn('cache/auto_sales_2020_onward/manifest.json',paths)
            self.assertNotIn('processed/chloe_2020_onward/train 2.parquet',paths)
            self.assertEqual((release['previous_release_id'],release['intended_visibility']),('v1','private'))
            self.assertEqual(release['cleaned_labeled_rows'],len(clean))
            for f in release['files']:
                self.assertEqual(f['sha256'],wf.sha256(Path(directory)/'data'/f['path']))
            changed=dict(config,train_start='2021-01-01')
            with self.assertRaises(ValueError):
                wf.write_release(changed,'v3',[])
            self.assertIn('setting train_start',' '.join(wf.release_status(changed)['problems']))
            (processed/'test.parquet').write_bytes(b'edited by hand')
            self.assertIn('test.parquet: checksum',' '.join(wf.release_status(config)['problems']))


class MarketFeatureTests(unittest.TestCase):
    def test_market_features_only_use_past_information(self):
        with TemporaryDirectory() as directory:
            config=wf.settings(directory)
            listing_day=date(2024,5,15)
            vins=iter(range(1000))
            def car(start,sold,price=30000.0,dealer='A',model='ESCAPE',trim='SE',vin=None,state='MI'):
                start,sold=date.fromisoformat(start),date.fromisoformat(sold)
                return dict(WEBSITE_ID=dealer,OPPORTUNITY_START_DATE=start,STATUS_CHANGE_DATE=sold,
                            DOM_ACTIVE=float((sold-start).days),VEHICLE_YEAR=2020.0,FIRST_LISTED_PRICE=price,
                            MAKE='Ford',MODEL=model,STATE=state,BODY_TYPE='SUV',TRIM=trim,
                            PSEUDO_VIN=vin or f'vin{next(vins)}')
            market=[
                car('2024-05-01','2024-06-01',dealer='B'),           # still for sale on May 15 -> supply
                car('2024-04-01','2024-05-10',99999.0),              # gone; sale not known yet
                car('2024-03-01','2024-05-01',99999.0),              # sold in last 30 known days, but not before May
                car('2024-05-15','2024-07-01',dealer='B'),           # listed the same day -> not counted
                car('2024-04-20','2024-05-15',dealer='B'),           # gone on May 15
                car('2024-01-01','2024-04-06',20000.0),              # comparable, outside 30-day window
                car('2024-01-01','2024-04-07',24000.0),              # comparable, inside 30-day window
                car('2024-01-15','2024-02-10',18000.0),              # comparable, fast sale
                car('2023-11-01','2024-01-20',99999.0),              # too old for the 3-month window
                car('2024-01-10','2024-03-01',90000.0,trim='GT',state='OH',dealer='C'),  # other trim, other state
                # the sampled cars themselves (sold later): only used to look up their trim
                car('2024-05-15','2024-07-02',22000.0,vin='target-vin'),
                car('2024-05-15','2024-07-02',22000.0,vin='no-trim-vin',trim=None),
            ]
            cache=Path(config['market_cache_dir']); cache.mkdir(parents=True)
            processed=Path(config['processed_dir']); processed.mkdir(parents=True)
            sampled=dict(OPPORTUNITY_START_DATE=listing_day,STATE='MI',BODY_TYPE='SUV',MAKE='FORD',MODEL='ESCAPE',
                         vehicle_year=2020.0,WEBSITE_ID='A',first_listed_price=22000.0)
            clean=pd.DataFrame([dict(row_id='target-car',PSEUDO_VIN='target-vin',**sampled),
                                dict(row_id='no-trim-car',PSEUDO_VIN='no-trim-vin',**sampled)])
            with duckdb.connect() as con:
                con.register('market_rows',pd.DataFrame(market))
                con.sql('SELECT * FROM market_rows').write_parquet(str(cache/'market_2024-05.parquet'))
                con.register('clean_rows',clean)
                con.sql('SELECT * FROM clean_rows').write_parquet(str(processed/'clean_labeled.parquet'))
            wf.build_market_features(config)
            with duckdb.connect() as con:
                rows=con.read_parquet(str(processed/'market_features.parquet')).df().set_index('row_id')
            row=rows.loc['target-car']
            self.assertEqual(row.listing_trim,'SE')
            self.assertEqual(row.local_supply,1)
            self.assertEqual(row.sold_last_30d,2)
            self.assertAlmostEqual(row.market_days_supply,15.0)
            # same trim in the same state: 18000, 20000, 24000 -> median 20000 (the GT is not used)
            self.assertEqual(row.price_compared_with,'state_trim')
            self.assertAlmostEqual(row.price_to_market,22000/20000)
            self.assertEqual(row.dealer_sales_90d,3)
            self.assertAlmostEqual(row.dealer_slow_rate_90d,2/3)
            # unknown trim: falls back to the same model and year without trim in the state.
            # (Only 3 MI comparables; the OH GT counts only for the US level.)
            other=rows.loc['no-trim-car']
            self.assertEqual(other.listing_trim,'__MISSING__')
            self.assertEqual(other.price_compared_with,'state')
            self.assertAlmostEqual(other.price_to_market,22000/20000)


class MetricTests(unittest.TestCase):
    def test_threshold_and_scores(self):
        y=np.array([0,0,1,1,0,1,0,0,0,1])
        prob=np.array([.1,.2,.8,.7,.3,.9,.25,.2,.1,.35])
        threshold=wf.best_f1_threshold(y,prob)
        scores=wf.score_predictions(y,prob,threshold)
        self.assertEqual(scores['f1'],1.0)
        self.assertEqual(scores['precision_at_top_10pct'],1.0)
        self.assertTrue(0<=scores['brier_score']<=1)


class StateNameTests(unittest.TestCase):
    def test_state_names_become_codes(self):
        values = [" Texas ", "TX", "tx", "TEXAS TX", "OF GEORGIA", "Flint, MI", "FL.",
                  "OF NEW IA", "HONDA", "AA", "", None]
        expected = ["TX", "TX", "TX", "TX", "GA", "MI", "FL",
                    "IA", "__OTHER__", "__OTHER__", "__MISSING__", "__MISSING__"]
        with duckdb.connect() as con:
            con.register("t", pd.DataFrame({"s": values}))
            df = con.sql("SELECT " + wf.clean_category("s", "STATE") + " FROM t").df()
        self.assertEqual(list(df.STATE), expected)


if __name__=='__main__':
    unittest.main()
