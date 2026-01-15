"""Message Passing Interface (MPI) for inter-process communication."""

import concurrent.futures
import pickle
import pprint
import socket
import struct

from loguru import logger

# localhost
HOST = "127.0.0.1"


def next_power_of_two(x: int):
    return 1 << (x - 1).bit_length()


def serialize_message(message: object) -> bytes:
    return pickle.dumps(message)


def get_available_port():
    sock = socket.socket()
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    return port


def send_data(socket, data):
    """Adapted from: https://stackoverflow.com/a/63532988."""
    # logger.info(f"[meow.network] sending {len(data)} bytes...")
    socket.sendall(struct.pack(">I", len(data)) + data)


def receive_data(socket):
    """Adapted from: https://stackoverflow.com/a/63532988."""
    chunk_size = 4096 * 8
    data_size_packed = socket.recv(4)
    if not data_size_packed:
        return data_size_packed
    data_size = struct.unpack(">I", data_size_packed)[0]
    received_data = b""
    remaining_size = min(next_power_of_two(data_size), chunk_size)
    while remaining_size > 0:
        received_data += socket.recv(remaining_size)
        remaining_size = data_size - len(received_data)
        # logger.info(f"[meow.network] ... received {len(received_data)}/{data_size} bytes.")
    return received_data


class ClientHandler:
    def __init__(self, client_socket, client_address, callable_obj, timeout):
        self._socket = client_socket
        self._address = client_address
        self._callable_obj = callable_obj
        self._timeout = timeout

    def run(self):
        with self._socket:
            try:
                while True:
                    print(f"\n<server: client process> Handling client @ {self._address}")
                    self._socket.settimeout(self._timeout)
                    message_bytes = receive_data(self._socket)
                    if not message_bytes:
                        break
                    # process bytes
                    message = pickle.loads(message_bytes)
                    print(f"<server: client process> Received message: \n{message}")
                    # send response
                    send_data(self._socket, serialize_message(self._callable_obj(message)))
            except Exception as ex:
                logger.error(f"<server: client process> [ERROR]: {ex}")
            finally:
                print(f"<server: client process> Finished client @ {self._address}")


class Server:
    def __init__(
        self,
        callable_obj,
        port: int = 65432,
        backlog: int = 5,
        client_socket_timeout: float = 120.0,
        terminate_after: int = None,
    ):
        assert port >= 1 and port <= 65535  # pylint: disable=chained-comparison
        self._callable_obj = callable_obj
        self._host = HOST
        self._port = port
        self._backlog = backlog

        self._client_socket_timeout = client_socket_timeout
        self._client_socket_counter = 0
        self._terminate_after = terminate_after

    def start(self):
        print(f"\n\nStarting Server @ (host, port) = ({self._host}, {self._port}).\n\n")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((self._host, self._port))
            s.listen(self._backlog)
            with concurrent.futures.ThreadPoolExecutor() as executor:
                futures = []
                while True:
                    print(f"<server: main process> Server({self._host}, {self._port}): waiting for connection...")
                    client_socket, client_address = s.accept()  # wait for connection
                    self._client_socket_counter += 1
                    client_handler = ClientHandler(
                        client_socket,
                        client_address,
                        self._callable_obj,
                        self._client_socket_timeout,
                    )
                    print(f"<server: main process> Server({self._host}, {self._port}): new client @ {client_address}")
                    futures.append(executor.submit(client_handler.run))
                    if self._terminate_after and self._client_socket_counter >= self._terminate_after:
                        print(
                            "<server: main process> Terminating server (main process): "
                            "reached max number of client sockets."
                        )
                        break


class Client:
    """Client.

    Parameters
    ----------
    host :
        hostname, IP address or empty string.
    port : int
        Integer from 1-65535
    """

    def __init__(
        self,
        port: int = 65432,
    ) -> None:
        assert port >= 1 and port <= 65535  # pylint: disable=chained-comparison
        self._host = HOST
        self._port = port

    def send(
        self,
        *messages,
        print_response: bool = False,
    ):
        returned_messages = []
        pp = pprint.PrettyPrinter(indent=4)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((self._host, self._port))
            for msg in messages:
                msg_bytes = serialize_message(msg)
                send_data(s, msg_bytes)
                received_bytes = receive_data(s)
                received_msg_dict = pickle.loads(received_bytes)
                if print_response:
                    pp.pprint(received_msg_dict)
                received_msg = received_msg_dict
                returned_messages.append(received_msg)

        if len(messages) == 1:
            return returned_messages[0]
        return returned_messages


def launch_object_server(obj, port: int = 65432):
    def execute_on_remote(input_for_exec):
        attr, args, kwargs = input_for_exec["attr"], input_for_exec["args"], input_for_exec["kwargs"]
        method_or_attribute = getattr(obj, attr)
        if callable(method_or_attribute):  # pylint: disable=no-else-return
            method = method_or_attribute
            return method(*args, **kwargs)
        else:
            attribute = method_or_attribute
            return attribute

    server = Server(callable_obj=execute_on_remote, port=port)
    server.start()
