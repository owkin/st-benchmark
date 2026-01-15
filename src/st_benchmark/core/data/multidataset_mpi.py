"""Message-Passing Interface for MultiDataset (sharing data between processes)."""

from typing import TYPE_CHECKING

import json
import os.path

import filelock
from loguru import logger

if TYPE_CHECKING:
    import st_benchmark.config.core as config_core

from st_benchmark import constants
from st_benchmark.core.data import multidataset
from st_benchmark.utils.mpi import Client, get_available_port, launch_object_server


def clear_runtime_files():
    """Clear files that store data about active multidataset servers."""
    files = list(constants.DATASET_MPI_MANAGEMENT_PATH.glob("multidatasetserver_*.json"))
    logger.warning(f"Deleting files {files}")
    for ff in files:
        ff.unlink()


def get_port_from_data_hash(data_hash: str):
    """Get port from dataset server whose data match data_hash.

    Parameters
    ----------
    data_hash: str
        Hash of data configuration
    """
    fname = constants.DATASET_MPI_MANAGEMENT_PATH / f"multidatasetserver_{data_hash}.json"
    if not fname.is_file():
        return None
    with open(fname, "r") as ff:
        hash2server_info = json.load(ff)
    server_info = hash2server_info[data_hash]
    return server_info["port"]


class MultiDatasetServer:
    """Class defining a MultiDataset server for inter-process data sharing.

    Parameters
    ----------
    config_data: st_benchmark.config.core.DataConfig
        Parameters defining data to be loaded and served.
    """

    def __init__(self, config_data):
        # Lazy import to avoid circular dependency
        import st_benchmark.config.core as config_core
        if not isinstance(config_data, config_core.DataConfig):
            raise TypeError(f"config_data must be a DataConfig, got {type(config_data)}")
        self._config_data = config_data
        self._data_hash = config_data.context_hash
        self._config_data = config_data
        self._management_file = constants.DATASET_MPI_MANAGEMENT_PATH / f"multidatasetserver_{self._data_hash}.json"
        self._port = None
        self._is_running = False
        self._dataset = None
        self._cleanup = True

    @property
    def port(self):
        """Port in localhost used by the server."""
        return self._port

    @property
    def is_running(self):
        """If True, indicates that a server is running with config_data."""
        return self._is_running

    def start(self):
        """Start server."""
        if self._is_running:
            logger.warning(f"Server already running ({self._data_hash})")
        with filelock.FileLock(constants.DATASET_MPI_LOCK_FILE):
            if self._management_file.is_file():
                with open(self._management_file, "r") as ff:
                    hash2server_info = json.load(ff)
                server_info = hash2server_info[self._data_hash]
                self._port = server_info["port"]
                # update server info file
                logger.warning(f"MultiDatasetServer(data_hash={self._data_hash}) already running @ port {self._port}")
                self._is_running = True
                self._cleanup = False
            else:
                self._port = get_available_port()
                hash2server_info = {}
                hash2server_info[self._data_hash] = {}
                hash2server_info[self._data_hash]["port"] = self._port
                logger.warning(f"Launching MultiDatasetServer(data_hash={self._data_hash}) @ port {self._port}")
                with open(self._management_file, "w") as ff:
                    json.dump(hash2server_info, ff, sort_keys=True, indent=4, separators=(",", ": "))

        if not self._is_running:
            self._is_running = True
            self._dataset = multidataset.MultiDataset.from_data_config(self._config_data)
            try:
                launch_object_server(self._dataset, port=self._port)
            except KeyboardInterrupt:
                self.cleanup()

    def cleanup(self):
        """Delete server management file.

        The file (in meow/runtime) indicates that server is running with config_data.
        """
        if self._cleanup:
            if os.path.exists(self._management_file):
                os.remove(self._management_file)


class MultiDatasetClient:
    """Client used to communicate (request data) with a MultiDataset server.

    Parameters
    ----------
    config_data: st_benchmark.config.core.DataConfig
        Data configuration.
    """

    def __init__(self, config_data):
        # Lazy import to avoid circular dependency
        import st_benchmark.config.core as config_core
        if not isinstance(config_data, config_core.DataConfig):
            raise TypeError(f"config_data must be a DataConfig, got {type(config_data)}")
        self._data_hash = config_data.context_hash
        self._port = get_port_from_data_hash(self._data_hash)
        if self._port is None:
            raise RuntimeError(f"No MultiDatasetServer running with data hash {self._data_hash}")
        self._client = Client(port=self._port)

    def __len__(self) -> int:
        message = {
            "attr": "__len__",
            "args": (),
            "kwargs": {},
        }
        output = self._client.send(message)
        return output

    def __getitem__(self, item: int):
        message = {
            "attr": "__getitem__",
            "args": (item,),
            "kwargs": {},
        }
        output = self._client.send(message)
        return output

    @property
    def labels_dataframes(self):
        """See :attr:`meow.dataset.multidataset.MultiDataset.labels_dataframes`."""
        message = {
            "attr": "labels_dataframes",
            "args": (),
            "kwargs": {},
        }
        output = self._client.send(message)
        return output

    @property
    def features_dataframes(self):
        """See :attr:`meow.dataset.multidataset.MultiDataset.features_dataframes`."""
        message = {
            "attr": "features_dataframes",
            "args": (),
            "kwargs": {},
        }
        output = self._client.send(message)
        return output

    @property
    def metadata_dataframe(self):
        """See :attr:`meow.dataset.multidataset.MultiDataset.metadata_dataframe`."""
        message = {
            "attr": "metadata_dataframe",
            "args": (),
            "kwargs": {},
        }
        output = self._client.send(message)
        return output

    @property
    def tasks(self):
        """See :attr:`meow.dataset.multidataset.MultiDataset.tasks`."""
        message = {
            "attr": "tasks",
            "args": (),
            "kwargs": {},
        }
        output = self._client.send(message)
        return output

    @property
    def modalities(self):
        """See :attr:`meow.dataset.multidataset.MultiDataset.modalities`."""
        message = {
            "attr": "modalities",
            "args": (),
            "kwargs": {},
        }
        output = self._client.send(message)
        return output

    def get_dataframe_indices(self):
        """See :meth:`meow.dataset.multidataset.MultiDataset.get_dataframe_indices`."""
        message = {
            "attr": "get_dataframe_indices",
            "args": (),
            "kwargs": {},
        }
        output = self._client.send(message)
        return output
