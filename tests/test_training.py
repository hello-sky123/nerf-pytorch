"""训练日志的测试。在仓库根目录运行：python -m unittest discover -s tests"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_nerf import TRAIN_LOG_FIELDS, open_train_log  # noqa: E402


class TestTrainLog(unittest.TestCase):

    def write_run(self, path, steps):
        with open_train_log(path, 0) as f:
            for s in steps:
                f.write(f'{s},0.1,20.0,20.5,0.0005\n')

    def read_steps(self, path):
        with open(path) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0], ','.join(TRAIN_LOG_FIELDS))
        return [int(line.split(',')[0]) for line in lines[1:]]

    def test_new_file_has_header(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'train_log.csv')
            open_train_log(path, 0).close()
            self.assertEqual(self.read_steps(path), [])

    def test_resume_drops_steps_after_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'train_log.csv')
            self.write_run(path, [100, 200, 300, 400, 500])
            # 上次在第 500 步之后中断，最后一个 checkpoint 是第 300 步：400、500 会重新训练
            with open_train_log(path, 300) as f:
                f.write('400,0.1,21.0,21.5,0.0005\n')
            self.assertEqual(self.read_steps(path), [100, 200, 300, 400])

    def test_fresh_start_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'train_log.csv')
            self.write_run(path, [100, 200])
            open_train_log(path, 0).close()  # --no_reload：从第 1 步重新训练
            self.assertEqual(self.read_steps(path), [])

    def test_rows_reach_disk_before_close(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'train_log.csv')
            f = open_train_log(path, 0)
            f.write('100,0.1,20.0,20.5,0.0005\n')
            self.assertEqual(self.read_steps(path), [100])  # 行缓冲：训练进行中就能读到
            f.close()


if __name__ == '__main__':
    unittest.main()
