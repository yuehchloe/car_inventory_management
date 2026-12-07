"""Regression checks for acquisition, cleaning, splitting, and model fitting."""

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
            add('late-label','2023-10-01',150)
            add('immature','2026-11-20',5)
            add('missing-duration','2022-01-01',None)
            add('negative-duration','2022-01-01',-1)
            add('future-start','2022-01-01',20, STATUS_CHANGE_DATE=date(2021,1,1))
            add('no-site','2022-01-01',20, WEBSITE_ID=None)
            add('new-car','2022-01-01',20, INVENTORY_TYPE='New')
            with duckdb.connect() as con:
                con.register('fixture',pd.DataFrame(rows))
                con.sql('SELECT * FROM fixture').write_parquet(str(cache/'sample.parquet'))
            manifest={'complete':True,'snapshot_status_date':'2026-11-30',
                      'months':{'fixture':{'file':'sample.parquet'}}}
            report = wf.clean_and_split(config,manifest)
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
            self.assertNotIn('train-positive',set(validation.PSEUDO_VIN))
            self.assertEqual(set(train.target),{0,1})
            self.assertEqual(set(validation.target),{0,1})
            self.assertEqual(set(test.target),{0,1})
            self.assertEqual(report['VIN_overlap_rows_removed'],1)
            for invalid in ('immature','missing-duration','negative-duration','future-start','no-site','new-car'):
                self.assertNotIn(invalid,set(clean.PSEUDO_VIN))
            self.assertEqual(sum(s['rows_removed'] for s in report['cleaning_audit']),len(rows)-len(clean))


class ModelTests(unittest.TestCase):
    def test_train_only_transforms_and_saved_predictions(self):
        import joblib
        with TemporaryDirectory() as directory:
            config=wf.settings(directory)
            rng=np.random.default_rng(42)
            frames={}
            for split,n,year in [('train',240,2022),('validation',100,2024),('test',100,2025)]:
                price=rng.normal(10,1,n)
                age=rng.integers(1,15,n).astype(float)
                month=rng.integers(1,13,n)
                target=(price+age/10+rng.normal(0,0.2,n)>10.7).astype(int)
                frame=pd.DataFrame({
                    'row_id':[f'{split}-{i}' for i in range(n)],
                    'PSEUDO_VIN':[f'{split}-vin-{i}' for i in range(n)],
                    'OPPORTUNITY_START_DATE':pd.to_datetime([f'{year}-02-01']*n),
                    'label_available_date':pd.to_datetime([f'{year}-06-01']*n),
                    'target':target,'log_first_price':price,'vehicle_age':age,
                    'listing_year':np.repeat(float(year),n),'listing_month':month.astype(str),
                    'month_sin':np.sin(2*np.pi*month/12),'month_cos':np.cos(2*np.pi*month/12),
                })
                for name in wf.CATEGORICAL:
                    frame[name]=np.where(age>7,'OLDER','NEWER')
                if split!='train':
                    frame.loc[:5,'MAKE']='UNSEEN_IN_TRAIN'
                frame.loc[0,'log_first_price']=np.nan
                frames[split]=frame
            results=wf.train_models(frames,config,progress=lambda *a,**k:None)
            self.assertEqual(len(results['search']),9)
            self.assertEqual(len(results['metrics']),8)
            for family in ('logistic_regression','bernoulli_naive_bayes'):
                p=results['probabilities'][family]['test']
                self.assertTrue(np.all((p>=0)&(p<=1)))
                stored=joblib.load(Path(config['artifact_dir'])/f'{family}.joblib')
                np.testing.assert_allclose(stored.predict_proba(frames['test'][wf.FEATURES])[:,1],p)
                encoder=stored.named_steps['preprocess'].named_transformers_['category']
                self.assertNotIn('UNSEEN_IN_TRAIN',encoder.categories_[0])
            self.assertTrue(Path(config['artifact_dir'],'metrics.csv').is_file())
            self.assertEqual(len(wf.plot_results(results,config)),3)


if __name__=='__main__':
    unittest.main()
