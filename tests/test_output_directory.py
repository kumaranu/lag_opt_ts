import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lag_opt_lib.readIn import read_in


class OutputDirectoryTests(unittest.TestCase):
    def run_read_in(self, output_dir):
        argv = ['main.py', '--output_dir', str(output_dir), '--job_type', 'ts_lag']
        with patch.object(sys, 'argv', argv), patch('lag_opt_lib.readIn.get_logger'):
            return read_in()

    def test_existing_files_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / 'outputs'
            output_dir.mkdir()
            existing_file = output_dir / 'previous-result.txt'
            existing_file.write_text('keep this result')

            args = self.run_read_in(output_dir)

            self.assertEqual(existing_file.read_text(), 'keep this result')
            self.assertEqual(args.output_dir.parent, output_dir)
            self.assertTrue(args.output_dir.is_dir())
            self.assertEqual(Path(args.all_path_e_file), args.output_dir / 'all_path_e.txt')

    def test_repeated_runs_get_distinct_directories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / 'nested' / 'outputs'

            first = self.run_read_in(output_dir)
            result = first.output_dir / 'result.txt'
            result.write_text('first run')
            second = self.run_read_in(output_dir)

            self.assertNotEqual(first.output_dir, second.output_dir)
            self.assertEqual(result.read_text(), 'first run')
            self.assertEqual(second.output_dir.parent, output_dir)

    def test_repeated_runs_do_not_modify_previous_log(self):
        logger = logging.getLogger('my_logger')
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                argv = ['main.py', '--output_dir', temp_dir]
                with patch.object(sys, 'argv', argv):
                    first = read_in()
                    first_log = first.output_dir / 'lag_opt.log'
                    contents = first_log.read_text()
                    read_in()
                    self.assertEqual(first_log.read_text(), contents)
        finally:
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                handler.close()


if __name__ == '__main__':
    unittest.main()
