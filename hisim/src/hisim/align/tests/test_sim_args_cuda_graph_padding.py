import argparse

from hisim.simulation.sim_args import SimulationArgs
from hisim.simulation.manager.config import ConfigManager


def test_standalone_simulation_cli_accepts_cuda_graph_padding_config():
    parser = argparse.ArgumentParser()
    SimulationArgs.add_cli_args(parser)

    namespace = parser.parse_args(
        [
            "--sim-cuda-graph-enabled",
            "--sim-cuda-graph-padding-enabled",
            "--sim-cuda-graph-batch-sizes",
            "1,2,4,8,12,16,24,32",
        ]
    )
    config = SimulationArgs.from_cli_args(namespace)

    assert config.scheduler.cuda_graph_enabled is True
    assert config.scheduler.cuda_graph_padding_enabled is True
    assert config.scheduler.cuda_graph_batch_sizes == [1, 2, 4, 8, 12, 16, 24, 32]


def test_standalone_simulation_cli_can_disable_padding_explicitly():
    parser = argparse.ArgumentParser()
    SimulationArgs.add_cli_args(parser)

    namespace = parser.parse_args(
        [
            "--sim-cuda-graph-enabled",
            "--no-sim-cuda-graph-padding-enabled",
            "--sim-cuda-graph-batch-sizes",
            "1,2,4,8",
        ]
    )
    config = SimulationArgs.from_cli_args(namespace)

    assert config.scheduler.cuda_graph_enabled is True
    assert config.scheduler.cuda_graph_padding_enabled is False
    assert config.scheduler.cuda_graph_batch_sizes == [1, 2, 4, 8]


def test_standalone_simulation_can_inherit_sglang_server_args():
    config = ConfigManager._parse_server_args(
        {
            "disable_cuda_graph": False,
            "disable_cuda_graph_padding": False,
            "cuda_graph_bs": [1, 2, 4, 8, 12, 16, 24, 32],
        },
        "sglang",
    )

    assert config.cuda_graph_enabled is True
    assert config.cuda_graph_padding_enabled is True
    assert config.cuda_graph_batch_sizes == [1, 2, 4, 8, 12, 16, 24, 32]
