import networkx as nx
import ptgraph

# DGL is only needed for legacy .bin files
try:
    import dgl

    DGL_AVAILABLE = True
except ImportError:
    DGL_AVAILABLE = False


class GraphConverter:
    """
    Loads graph files and converts them to networkx Graph objects.

    Supports two formats:
        - .pt  (ptgraph) — loaded with ptgraph, no DGL dependency
        - .bin (legacy)  — loaded with DGL (requires DGL to be installed)
    """

    # ------------------------------------------------------------------ #
    #  .pt (ptgraph) loading
    # ------------------------------------------------------------------ #

    def _load_ptgraph_as_networkx(self, filepath):
        """Load a .pt file via ptgraph and convert to an undirected networkx Graph."""
        graphs, _ = ptgraph.load_graphs(filepath)
        graph = ptgraph.remove_self_loop(graphs[0])
        G = nx.Graph(ptgraph.to_networkx(graph))
        G.pg = {"ndata": graph.ndata, "edata": graph.edata}
        return G

    # ------------------------------------------------------------------ #
    #  .bin (DGL legacy) loading
    # ------------------------------------------------------------------ #

    def _load_bin_as_networkx(self, filepath):
        """Load a .bin file via DGL and convert to an undirected networkx Graph."""
        if not DGL_AVAILABLE:
            raise ImportError(
                "DGL is required to load legacy .bin graph files but is not installed."
            )
        graphs, _ = dgl.load_graphs(filepath)
        graph = dgl.remove_self_loop(graphs[0])
        G = nx.Graph(dgl.to_networkx(graph))
        G.pg = {"ndata": graph.ndata, "edata": graph.edata}
        return G

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def get_networkx_object(self, filepath):
        """
        Load a graph file and return a networkx Graph.

        Parameters:
            filepath: Path to a .pt or .bin file. Format is inferred from extension.
        """
        if str(filepath).endswith(".pt"):
            return self._load_ptgraph_as_networkx(filepath)
        else:
            return self._load_bin_as_networkx(filepath)


class Graphs:
    """
    Lazily loads and caches networkx graphs for a set of simulations.

    Supports both .pt and legacy .bin files via GraphConverter.
    """

    def __init__(self, dataframe, graph_converter):
        self.bin_file_path = dataframe["bin_file_path"].tolist()
        self.graph_converter = graph_converter
        self.graphs = [None] * len(dataframe)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.get(i) for i in range(*index.indices(len(self)))]
        return self.get(index)

    def __iter__(self):
        for i in range(len(self)):
            yield self.get(i)

    def get(self, index):
        """Return the NetworkX graph for a simulation, loading it if needed."""
        try:
            graph = self.graphs[index]
        except IndexError:
            raise IndexError("Simulation index out of range") from None

        if graph is None:
            graph = self.graph_converter.get_networkx_object(self.bin_file_path[index])
            self.graphs[index] = graph
        return graph
