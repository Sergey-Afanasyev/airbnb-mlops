from io import BytesIO

import pandas as pd
import pytest

from src import data


def test_read_s3_csv_with_mocked_client(monkeypatch):
    csv_body = BytesIO(b'listing_id,snapshot_date,price\n0001,2026-03-21,100\n')
    captured = {}

    class FakeS3Client:
        def get_object(self, **kwargs):
            captured['object_args'] = kwargs
            return {'Body': csv_body}

    def fake_boto3_client(service, **kwargs):
        captured['service'] = service
        captured['client_args'] = kwargs
        return FakeS3Client()

    monkeypatch.setenv('access_key', 'test-access-key')
    monkeypatch.setenv('secret_key', 'test-secret-key')
    monkeypatch.setattr(data.boto3, 'client', fake_boto3_client)

    result = data.read_s3_csv(bucket='test-bucket', key='test.csv')

    assert captured['service'] == 's3'
    assert captured['object_args'] == {'Bucket': 'test-bucket', 'Key': 'test.csv'}
    assert captured['client_args']['aws_access_key_id'] == 'test-access-key'
    assert result.loc[0, 'listing_id'] == '0001'
    assert pd.api.types.is_string_dtype(result['listing_id'])
    assert csv_body.closed


def test_split_snapshots_removes_identical_duplicates(sample_df):
    with_duplicate = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)

    train, validation, test = data.split_snapshots(with_duplicate)

    assert (len(train), len(validation), len(test)) == (3, 3, 3)
    assert train['snapshot_date'].eq('2026-03-21').all()
    assert validation['snapshot_date'].eq('2026-06-19').all()
    assert test['snapshot_date'].eq('2026-09-17').all()


def test_split_snapshots_rejects_missing_columns(sample_df):
    with pytest.raises(ValueError, match='Отсутствуют колонки'):
        data.split_snapshots(sample_df.drop(columns='price'))


def test_split_snapshots_rejects_unknown_date(sample_df):
    invalid = sample_df.copy()
    invalid.loc[0, 'snapshot_date'] = '2026-12-01'

    with pytest.raises(ValueError, match='неожиданной датой'):
        data.split_snapshots(invalid)


def test_split_snapshots_rejects_conflicting_listings(sample_df):
    conflicting_row = sample_df.iloc[[0]].copy()
    conflicting_row.loc[:, 'price'] = 999.0
    invalid = pd.concat([sample_df, conflicting_row], ignore_index=True)

    with pytest.raises(ValueError, match='разные записи'):
        data.split_snapshots(invalid)
