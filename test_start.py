"""Launcher tests use mocked processes; never start/stop a real model or UI."""
import subprocess
import unittest
from unittest.mock import Mock, patch

import start


class StartupTests(unittest.TestCase):
    def setUp(self):
        patcher=patch.object(start,'ensure_model')
        self.download=patcher.start()
        self.addCleanup(patcher.stop)

    def test_check_never_launches(self):
        with patch.object(start,'preflight',return_value={}), patch.object(start,'launch') as launch:
            self.assertEqual(start.main(['--check']),0)
            launch.assert_not_called()
            self.download.assert_not_called()

    def test_dashboard_only_skips_model(self):
        dashboard=Mock(returncode=0)
        dashboard.poll.return_value=0
        with patch.object(start,'preflight',return_value={}) as preflight, \
             patch.object(start,'port_open',return_value=False), \
             patch.object(start,'wait_for_port'), \
             patch.object(start,'launch',return_value=dashboard) as launch, \
             patch.object(start,'stop') as stop:
            self.assertEqual(start.main(['--dashboard-only']),0)
            preflight.assert_called_once_with(True)
            self.download.assert_not_called()
            self.assertEqual(launch.call_count,1)
            self.assertIn('streamlit',launch.call_args.args[0])
            stop.assert_any_call(dashboard)
            stop.assert_any_call(None)

    def test_occupied_model_port_launches_and_connects_to_a_free_port(self):
        model = Mock()
        dashboard = Mock(returncode=0)
        dashboard.poll.return_value = 0
        with patch.object(start, 'preflight', return_value={}), \
             patch.object(start, 'port_open', side_effect=[False, True]), \
             patch.object(start.socket, 'socket') as socket_factory, \
             patch.object(start, 'wait_for_port') as wait, \
             patch.object(start, 'launch', side_effect=[model, dashboard]) as launch, \
             patch.object(start, 'stop') as stop:
            candidate = socket_factory.return_value.__enter__.return_value
            candidate.getsockname.return_value = ('127.0.0.1', 49317)
            self.assertEqual(start.main([]), 0)
            self.download.assert_called_once_with()
            candidate.bind.assert_called_once_with(('127.0.0.1', 0))
            model_args, model_env = launch.call_args_list[0].args
            _, dashboard_env = launch.call_args_list[1].args
            self.assertEqual(model_args[-2:], ['--port', '49317'])
            self.assertEqual(model_env['UNSLOTH_BASE_URL'], 'http://127.0.0.1:49317')
            self.assertEqual(dashboard_env['UNSLOTH_BASE_URL'], model_env['UNSLOTH_BASE_URL'])
            self.assertEqual(wait.call_args_list[0].args[:3], (model, '127.0.0.1', 49317))
            self.assertEqual([call.args[0] for call in stop.call_args_list], [dashboard, model])

    def test_occupied_dashboard_port_launches_nothing(self):
        with patch.object(start,'preflight',return_value={}), \
             patch.object(start,'port_open',return_value=True), \
             patch.object(start,'launch') as launch:
            self.assertEqual(start.main([]),1)
            launch.assert_not_called()
            self.download.assert_not_called()

    def test_model_start_failure_cleans_up_owned_process(self):
        model=Mock()
        with patch.object(start,'preflight',return_value={}), \
             patch.object(start,'port_open',return_value=False), \
             patch.object(start,'wait_for_port',side_effect=RuntimeError('test startup failure')), \
             patch.object(start,'launch',return_value=model) as launch, \
             patch.object(start,'stop') as stop:
            self.assertEqual(start.main([]),1)
            self.assertEqual(launch.call_count,1)
            stop.assert_any_call(model)
            self.download.assert_called_once_with()

    def test_ctrl_c_cleans_up_both_owned_processes(self):
        model=Mock();dashboard=Mock()
        dashboard.poll.side_effect=KeyboardInterrupt
        with patch.object(start,'preflight',return_value={}), \
             patch.object(start,'port_open',return_value=False), \
             patch.object(start,'wait_for_port'), \
             patch.object(start,'launch',side_effect=[model,dashboard]), \
             patch.object(start,'stop') as stop:
            self.assertEqual(start.main([]),0)
            self.assertEqual([c.args[0] for c in stop.call_args_list],[dashboard,model])

    def test_early_exit_is_not_reported_ready(self):
        process=Mock()
        process.poll.return_value=1
        with self.assertRaisesRegex(RuntimeError,'exited'), patch.object(start,'port_open') as port:
            start.wait_for_port(process,'127.0.0.1',8888,5)
        port.assert_not_called()

    @unittest.skipIf(start.os.name=='nt','POSIX process groups')
    def test_stubborn_owned_process_group_is_killed(self):
        process=Mock(pid=12345)
        process.wait.side_effect=[subprocess.TimeoutExpired('test',10),0]
        with patch.object(start.os,'killpg') as kill:
            start.stop(process)
            self.assertEqual([c.args[1] for c in kill.call_args_list],
                             [start.signal.SIGTERM,start.signal.SIGKILL])


if __name__=='__main__':
    unittest.main()
