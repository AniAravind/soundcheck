import io
import unittest
from unittest.mock import patch
from fastapi import HTTPException, UploadFile
from app import start_batch


class BatchUploads(unittest.IsolatedAsyncioTestCase):
    async def test_two_songs_are_queued_separately(self):
        files = [UploadFile(filename=name, file=io.BytesIO(b'audio'))
                 for name in ('one.wav', 'two.wav')]
        with patch('app.queue_song', side_effect=lambda name, data: {'filename': name}) as queue:
            result = await start_batch(files)
        self.assertEqual(queue.call_count, 2)
        self.assertEqual([j['filename'] for j in result['jobs']], ['one.wav', 'two.wav'])

    async def test_bad_file_rejects_batch_before_queueing(self):
        files = [UploadFile(filename=name, file=io.BytesIO(b'audio'))
                 for name in ('one.wav', 'bad.txt')]
        with patch('app.queue_song') as queue:
            with self.assertRaises(HTTPException):
                await start_batch(files)
            queue.assert_not_called()

    async def test_batch_size_limit(self):
        with self.assertRaises(HTTPException):
            await start_batch([])
        with self.assertRaises(HTTPException):
            await start_batch([None] * 9)
