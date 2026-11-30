"""Neural networks used by the self-contained PRG experiments.

This file contains only the proposed dual-stream graph network used by the
Base, continuation, binary-contact, CCD-supervised, and PRG experiments.
External comparison architectures live in ``baseline_models.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch_geometric.utils import scatter

tgScatter = scatter

# custom class
'''
Custom Data Object:

Used by converters.
'''
from torch_geometric.nn import MessagePassing

class SimpleMLP(torch.nn.Module):
    def __init__(self,input_width,hidden_width,hidden_depth,output_width):
        super().__init__()
        self.hidden_depth = hidden_depth
        self.lin_first = torch.nn.Linear(input_width,hidden_width, dtype=torch.float32)
        if hidden_depth>1:
            # if more than one hidden layers
            self.lin_between = torch.nn.ModuleList([torch.nn.Linear(hidden_width,hidden_width, dtype=torch.float32) for i in range(hidden_depth-1)])
        self.lin_last = torch.nn.Linear(hidden_width,output_width, dtype=torch.float32)

        self.ActFunc = torch.nn.ReLU()

    def forward(self,x):
        # through first
        x = self.lin_first(x)
        x = self.ActFunc(x)
        # between
        if self.hidden_depth>1:
            for layer in self.lin_between:
                skip = x
                x = layer(x)
                x = torch.add(self.ActFunc(x), skip)
        # final layer
        x = self.lin_last(x)
        return x


class Processor(MessagePassing):

    # see Point Cloud Classification example notebook on torch_geometric documentation to understand various steps

    def __init__(self,
                 NodalEmbedDim,
                 EdgeEmbedDim,
                 EdgeEmbedDim_WldSp,
                 MLP_Phi_Width,
                 MLP_Phi_Depth,
                 MLP_Phi_Width_WldSp,
                 MLP_Phi_Depth_WldSp,
                 MLP_Gamma_Width,
                 MLP_Gamma_Depth,
                 MessageDim,
                 MessageDim_WldSp):
        # 'add' aggregation mark, flow will matter if graph doesn't have symmetric edges (i.e. edge_index is
        # unidirectional)
        super().__init__(aggr='add', flow='source_to_target')
        self.phiNN = SimpleMLP(2*NodalEmbedDim + EdgeEmbedDim,
                               MLP_Phi_Width,
                               MLP_Phi_Depth,
                               MessageDim)
        self.phiNN_WldSp = SimpleMLP(2*NodalEmbedDim + EdgeEmbedDim_WldSp,
                                     MLP_Phi_Width_WldSp,
                                     MLP_Phi_Depth_WldSp,
                                     MessageDim_WldSp)
        self.gammaNN_New = SimpleMLP(NodalEmbedDim + MessageDim + MessageDim_WldSp,
                                     MLP_Gamma_Width,
                                     MLP_Gamma_Depth,
                                     NodalEmbedDim)
        self.Message_ij = None
        self.MessageWldSp_ij = None

    def forward(self, x, edge_feature_ji, edge_feature_ij, edge_index, edge_feature_ji_WrldSp,
                edge_feature_ij_WrldSp, edge_index_WrldSp):
        # x is encoded nodal feature [num_nodes, NodalEmbedDim]
        # edge_feature is encoded edge feature [num_edges, EdgeEmbedDim]
        # edge_index shape [2,num_edges]

        # Compute messages
        Msg_ij, MsgWldSp_ij = self.messageNew(NodalFeatures=x,
                                              EdgeIndex=edge_index,
                                              EdgeIndexWldSp=edge_index_WrldSp,
                                              EdgeFeatures_ij=edge_feature_ij,
                                              EdgeFeatures_ji=edge_feature_ji,
                                              EdgeFeatures_ij_WldSp=edge_feature_ij_WrldSp,
                                              EdgeFeatures_ji_WldSp=edge_feature_ji_WrldSp)

        # Edge Feature Updates using Computed Messages
        edge_feature_ij = torch.add(edge_feature_ij, Msg_ij)
        edge_feature_ji = torch.add(edge_feature_ji, Msg_ij, alpha=-1)
        edge_feature_ij_WrldSp = torch.add(edge_feature_ij_WrldSp, MsgWldSp_ij)
        edge_feature_ji_WrldSp = torch.add(edge_feature_ji_WrldSp, MsgWldSp_ij, alpha=-1)

        # Aggregate the messages
        AggrMsg_MshSp, AggrMsg_WldSp = self.aggregateNew(EdgeIndex_MshSp=edge_index,
                                                         EdgeIndex_WldSp=edge_index_WrldSp,
                                                         Src_Msg_ij=Msg_ij,
                                                         Src_MsgWldSp_ij=MsgWldSp_ij,
                                                         x_size0=x.size(0))

        # Update the Embeded Nodal Features using the Aggregated Messages
        x = self.updateNew(x=x,
                           AggrMsgMshSp=AggrMsg_MshSp,
                           AggrMsgWldSp=AggrMsg_WldSp)

        return x, edge_feature_ij, edge_feature_ji, edge_feature_ij_WrldSp, edge_feature_ji_WrldSp

    def messageNew(self, NodalFeatures, EdgeIndex, EdgeIndexWldSp, EdgeFeatures_ij, EdgeFeatures_ji,
                   EdgeFeatures_ij_WldSp, EdgeFeatures_ji_WldSp):
        # x_i,x_j has shape [num_edges, NodalFeatDim]

        # Create a view of tensors based on edge indices
        NodalFeatures_i_MshSp = NodalFeatures[EdgeIndex[0, :], :]
        NodalFeatures_j_MshSp = NodalFeatures[EdgeIndex[1, :], :]
        NodalFeatures_i_WldSp = NodalFeatures[EdgeIndexWldSp[0, :], :]
        NodalFeatures_j_WldSp = NodalFeatures[EdgeIndexWldSp[1, :], :]

        # create an input for phi analogy
        # input has shape [num_edges,2*NodalEmbedDim+EdgeEmbedDim]
        input_phi_ji_MshSp = torch.cat((NodalFeatures_i_MshSp, NodalFeatures_j_MshSp, EdgeFeatures_ij), dim=1)
        input_phi_ij_MshSp = torch.cat((NodalFeatures_j_MshSp, NodalFeatures_i_MshSp, EdgeFeatures_ji), dim=1)
        input_phi_ji_WldSp = torch.cat((NodalFeatures_i_WldSp, NodalFeatures_j_WldSp, EdgeFeatures_ij_WldSp), dim=1)
        input_phi_ij_WldSp = torch.cat((NodalFeatures_j_WldSp, NodalFeatures_i_WldSp, EdgeFeatures_ji_WldSp), dim=1)

        # pass input_phi to phi analogy
        # each_message refers to 2nd argument of gamma analogy before aggregation
        # each_message will have shape [num_edges,MessageDim] this is an aggregation
        message_ji_hat_MshSp = self.phiNN(input_phi_ji_MshSp)
        message_ij_hat_MshSp = self.phiNN(input_phi_ij_MshSp)
        message_ji_hat_WldSp = self.phiNN_WldSp(input_phi_ji_WldSp)
        message_ij_hat_WldSp = self.phiNN_WldSp(input_phi_ij_WldSp)

        # Construct a message which will be skew symmetric
        Message_ij = torch.mul(torch.add(message_ij_hat_MshSp, message_ji_hat_MshSp, alpha=-1), 0.5)
        MessageWldSp_ij = torch.mul(torch.add(message_ij_hat_WldSp, message_ji_hat_WldSp, alpha=-1), 0.5)

        return Message_ij, MessageWldSp_ij

    def aggregateNew(self, EdgeIndex_MshSp, EdgeIndex_WldSp, Src_Msg_ij, Src_MsgWldSp_ij, x_size0):
        r"""
        The implementation here is based on description of under-the-hood implementation done by torch_geometric for
        its default aggregation. Described in great detail at: https://pytorch-geometric.readthedocs.io/en/latest/advanced/sparse_tensor.html

        Specifically, look at the code snippets on how a simple aggregation is interpreted. The implementation here (and
        under the hood) is based on torch_geometric.utils.scatter method which in-turn is related torch_scatter.scatter
        method.

        Read more in GNN_Notes: Under the hood
        """
        # aggregation of mesh-space messages
        AggregatedMsg_MshSp = tgScatter(src=Src_Msg_ij,
                                        index=EdgeIndex_MshSp[1],
                                        dim=0,
                                        dim_size=x_size0,
                                        reduce='sum')
        # aggregation of mesh-space messages
        AggregatedMsg_WldSp = tgScatter(src=Src_MsgWldSp_ij,
                                        index=EdgeIndex_WldSp[1],
                                        dim=0,
                                        dim_size=x_size0,
                                        reduce='sum')

        return AggregatedMsg_MshSp, AggregatedMsg_WldSp

    def updateNew(self, x, AggrMsgMshSp, AggrMsgWldSp):
        r"""
        This function updates the embedded nodal features using the current embedded nodal features and aggregated
        message from mesh-space and world-space graphs.

        Args:
            x: Embedded Nodal Feature Tensor of shape [NumOfNodes, NodalEmbedDim]
            AggrMsgMshSp: output from the aggregator function; Tensor of shape [NumOfNodes, MessageDim]
            AggrMsgWldSp: output from the aggregator function; Tensor of shape [NumOfNodes, MessageDim]

        Returns:
            UpdatedNodalFeature: Updated nodal features in the embedded space of shape [NumOfNodes, NodalEmbedDim]

        """

        input_gamma = torch.cat((x, AggrMsgMshSp, AggrMsgWldSp), dim=1)

        updated_nodal_feature = self.gammaNN_New(input_gamma)

        return updated_nodal_feature


class GNN(torch.nn.Module):
    def __init__(
        self,
        NetArchParam,
        TrainStats,
        CollRadius,
    ):
        super().__init__()
        
        # NetArchParam = (Nodal Embedding Dimension, Edge Embedding Dimension, Nodal encoding MLP width, depth, Edge encoding MLP width, depth, rounds of message passing, Message generation MLP width and  depth)
        assert len(NetArchParam) == 28
        NodalFeatDim           = NetArchParam[0]
        EdgeFeatDim            = NetArchParam[1]
        NodalEmbedDim          = NetArchParam[2]
        EdgeEmbedDim           = NetArchParam[3]
        MLP_NodalEnc_Width     = NetArchParam[4]
        MLP_NodalEnc_Depth     = NetArchParam[5]
        MLP_EdgeEnc_Width      = NetArchParam[6]
        MLP_EdgeEnc_Depth      = NetArchParam[7]
        MLP_Phi_Width          = NetArchParam[8]
        MLP_Phi_Depth          = NetArchParam[9]
        MLP_Gamma_Width        = NetArchParam[10]
        MLP_Gamma_Depth        = NetArchParam[11]
        MsgPassRounds          = NetArchParam[12]
        MLP_Dec_Width          = NetArchParam[13]
        MLP_Dec_Depth          = NetArchParam[14]
        NumOutputs             = NetArchParam[15]
        GraphFeatDim           = NetArchParam[16]
        MessageDim             = NetArchParam[17]
        GraphEmbedDim          = NetArchParam[18]
        MLP_GraphEnc_Width     = NetArchParam[19]
        MLP_GraphEnc_Depth     = NetArchParam[20]
        EdgeFeatDim_WldSp      = NetArchParam[21]
        EdgeEmbedDim_WldSp     = NetArchParam[22]
        MLP_EdgeEnc_Width_WldSp= NetArchParam[23]
        MLP_EdgeEnc_Depth_WldSp= NetArchParam[24]
        MLP_Phi_Width_WldSp    = NetArchParam[25]
        MLP_Phi_Depth_WldSp    = NetArchParam[26]
        MessageDim_WldSp       = NetArchParam[27]
        self.NetArchParam = NetArchParam
        self.TrainStats = TrainStats
        self.NumOutputs = NumOutputs
        self.MsgPassRounds = MsgPassRounds
        self.CollisionRadius = CollRadius

        # objects for various parts of ML
        ## Encoders
        self.encode_nodal = SimpleMLP(NodalFeatDim, MLP_NodalEnc_Width, MLP_NodalEnc_Depth, NodalEmbedDim)
        self.encode_edge = SimpleMLP(EdgeFeatDim, MLP_EdgeEnc_Width, MLP_EdgeEnc_Depth, EdgeEmbedDim)
        self.encode_edge_WS = SimpleMLP(EdgeFeatDim_WldSp, MLP_EdgeEnc_Width_WldSp, MLP_EdgeEnc_Depth_WldSp, EdgeEmbedDim_WldSp)
        self.encode_graph_level = SimpleMLP(GraphFeatDim, MLP_GraphEnc_Width, MLP_GraphEnc_Depth, GraphEmbedDim)
        ## Processors
        self.processors = torch.nn.ModuleList([Processor(NodalEmbedDim,
                                                         EdgeEmbedDim,
                                                         EdgeEmbedDim_WldSp,
                                                         MLP_Phi_Width,
                                                         MLP_Phi_Depth,
                                                         MLP_Phi_Width_WldSp,
                                                         MLP_Phi_Depth_WldSp,
                                                         MLP_Gamma_Width,
                                                         MLP_Gamma_Depth,
                                                         MessageDim,
                                                         MessageDim_WldSp) for i in range(MsgPassRounds)])
        ## Decoders
        self.decoders = torch.nn.ModuleList([SimpleMLP(NodalEmbedDim,MLP_Dec_Width,MLP_Dec_Depth,1) for i in range(NumOutputs)])

        ## Store the number of paramters of the model
        self.TotalParameters, self.TotalTrainableParameters = self.CountNumberOfTrainableParameters()

    def forward(self, x, edge_index, graph_level, edge_index_WS):

        # COMPUTE EDGE FEATURES

        # Mesh Space
        # x_j,x_i has shape [num_edges, 3]:
        # we change the definition of x_j and x_i here to have x_i = x[edge_index[1,:]]
        # original: e[1]-e[0]
        disp_ji = x[edge_index[0, :], 0:3] - x[edge_index[1, :], 0:3]
        dist_ji = torch.linalg.vector_norm(disp_ji, ord=2, dim=1, keepdim=True)
        # edge_feature shape [num_edges,EdgeFeatDim=4]
        edge_feature_ji = torch.cat((disp_ji, dist_ji), dim=1)
        # edge_feature shape [num_edges,EdgeFeatDim=4]
        edge_feature_ij = torch.cat((torch.mul(-1, disp_ji), dist_ji), dim=1)

        # World Space
        # x_j,x_i has shape [num_edges, 3]
        disp_ji_WS = x[edge_index_WS[0, :], 0:3] - x[edge_index_WS[1, :], 0:3]
        dist_ji_WS = torch.linalg.vector_norm(disp_ji_WS, ord=2, dim=1, keepdim=True)
        # edge_feature shape [num_edges,EdgeFeatDim=4]
        edge_feature_ji_WS = torch.cat((disp_ji_WS, dist_ji_WS), dim=1)
        # edge_feature shape [num_edges,EdgeFeatDim=4]
        edge_feature_ij_WS = torch.cat((torch.mul(-1, disp_ji_WS), dist_ji_WS), dim=1)

        # ENCODERS

        # Nodal features encoding
        x = self.encode_nodal(x)

        # Edge features encoding
        # edge_feature shape [num_edges,EdgeFeatDim] goes in and encoded edge_feature shape [num_edges,EdgeEmbedDim]
        # comes out
        edge_feature_ji = self.encode_edge(edge_feature_ji)
        edge_feature_ij = self.encode_edge(edge_feature_ij)
        edge_feature_ji_WS = self.encode_edge_WS(edge_feature_ji_WS)
        edge_feature_ij_WS = self.encode_edge_WS(edge_feature_ij_WS)

        # Graph Level features
        graph_level_enc = self.encode_graph_level(graph_level)

        # PROCESSOR

        # Multiple rounds of message passing
        for MsgPassIteration in range(self.MsgPassRounds):
            ## at this point in code x has shape [records, NodalEmbedDim]
                x, edge_feature_ij, edge_feature_ji, edge_feature_ij_WS, edge_feature_ji_WS = (
                self.processors[MsgPassIteration](x=x,
                                                  edge_index=edge_index,
                                                  edge_feature_ji=edge_feature_ji,
                                                  edge_feature_ij=edge_feature_ij,
                                                  edge_index_WrldSp=edge_index_WS,
                                                  edge_feature_ji_WrldSp=edge_feature_ji_WS,
                                                  edge_feature_ij_WrldSp=edge_feature_ij_WS))
            ## at this point in code x has shape [records, NodalEmbedDim]

        # Take dot product b/w Final Updated Nodal Embedding after message passing with Graph-Level Embeddings (which have been set to be of same size to make dot product possible)
        x = torch.mul(x,graph_level_enc)
        ## x has shape [records, NodalEmbedDim]
        # DECODER will decode the final updated nodal embedded feature back to displacements
        x = torch.cat((self.decoders[0](x),self.decoders[1](x),self.decoders[2](x)),1)
        ## at this point in code x has shape [records, NumOutputs]

        return x
    def CountNumberOfTrainableParameters(self):
        TotalParameters = sum(p.numel() for p in self.parameters())
        TotalTrainableParameters = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return TotalParameters, TotalTrainableParameters



PROPOSED_MODEL_ARCHITECTURES = (
    "proposed_gnn",
    "base_gnn",
    "prg_gnn",
    "binary_contact_weighted_gnn",
    "coordinate_only_continuation",
    "online_ccd_gnn",
)


def create_model(
    architecture: str,
    net_arch_param: Sequence,
    train_stats,
    collision_radius: float | torch.Tensor,
    device: torch.device | str,
) -> nn.Module:
    """Create the proposed backbone under one of its controlled method labels."""
    architecture = str(architecture).strip().lower()
    if architecture not in PROPOSED_MODEL_ARCHITECTURES:
        raise ValueError(
            f"Unknown proposed architecture: {architecture}. "
            f"External baselines are defined in baseline_models.py."
        )
    radius = torch.as_tensor(collision_radius, dtype=torch.float32, device=device).reshape(1)
    return GNN(tuple(net_arch_param), train_stats, radius).to(device)


def parameter_count(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


__all__ = ["GNN", "PROPOSED_MODEL_ARCHITECTURES", "create_model", "parameter_count"]