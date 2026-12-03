import io
import unittest
from unittest.mock import patch
from fastapi import HTTPException, UploadFile
from app import start, start_batch


class BatchUploads(unittest.IsolatedAsyncioTestCase):
    async def test_two_songs_are_queued_separately(self):
        files = [UploadFile(filename=name, file=io.BytesIO(b'audio'))
                 for name in ('one.wav', 'two.wav')]
        with patch('app.queue_song',
                   side_effect=lambda name, data, backend: {'filename': name, 'backend': backend}) as queue:
            result = await start_batch(files)
        self.assertEqual(queue.call_count, 2)
        self.assertEqual([j['filename'] for j in result['jobs']], ['one.wav', 'two.wav'])
        self.assertEqual([j['backend'] for j in result['jobs']], ['custom', 'custom'])
        self.assertEqual([c.kwargs['backend'] for c in queue.call_args_list], ['custom', 'custom'])

    async def test_batch_can_select_demucs_backend(self):
        files = [UploadFile(filename='one.wav', file=io.BytesIO(b'audio'))]
        with patch('app.queue_song',
                   side_effect=lambda name, data, backend: {'filename': name, 'backend': backend}) as queue:
            result = await start_batch(files, backend='demucs')
        self.assertEqual(result['jobs'][0]['backend'], 'demucs')
        queue.assert_called_once()
        self.assertEqual(queue.call_args.kwargs['backend'], 'demucs')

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

    async def test_invalid_backend_is_rejected_before_queueing(self):
        files = [UploadFile(filename='one.wav', file=io.BytesIO(b'audio'))]
        with patch('app.queue_song') as queue:
            with self.assertRaises(HTTPException) as error:
                await start_batch(files, backend='unknown')
        self.assertEqual(error.exception.status_code, 400)
        queue.assert_not_called()

    async def test_single_upload_can_select_demucs_backend(self):
        file = UploadFile(filename='one.wav', file=io.BytesIO(b'audio'))
        with patch('app.queue_song', return_value={'backend': 'demucs'}) as queue:
            result = await start(file, backend='demucs')
        self.assertEqual(result['backend'], 'demucs')
        queue.assert_called_once()
        self.assertEqual(queue.call_args.kwargs['backend'], 'demucs')
