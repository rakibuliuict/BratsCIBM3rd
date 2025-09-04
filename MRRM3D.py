import torch
import torch.nn as nn
import torch.nn.functional as F

class Residual_Unit3d(nn.Module):
    """Residual Block with instance normalization."""
    def __init__(self, in_c, inter_c, out_c):
        super(Residual_Unit3d, self).__init__()
        self.unit = CNN_block3d(in_c, inter_c)

    def forward(self, x):
        x_ = self.unit(x)
        return x + x_

class CNN_block3d(nn.Module):
    """3D CNN Block with instance normalization."""
    def __init__(self, in_c, inter_c):
        super(CNN_block3d, self).__init__()
        self.conv1 = nn.Conv3d(in_c, inter_c, 3, 1, padding=1, bias=True)
        self.norm1 = nn.BatchNorm3d(inter_c)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.norm1(x1)
        x3 = self.activation(x2)
        return x3

class FRRU3d(nn.Module):
    """3D FRRU for the MRRN net."""
    def __init__(self, in_c, inter_c, up_scale, adjust_channel, max_p_size):
        super(FRRU3d, self).__init__()
        self.maxp = nn.MaxPool3d(kernel_size=(max_p_size, max_p_size, max_p_size))
        self.drop = nn.Dropout3d(p=0.5)
        self.cnn_block = nn.Sequential(
            nn.Conv3d(in_c, inter_c, 3, 1, padding=1, bias=True),
            nn.BatchNorm3d(inter_c),
            nn.ReLU(inplace=True),
            nn.Conv3d(inter_c, inter_c, 3, 1, padding=1, bias=True),
            nn.BatchNorm3d(inter_c),
            nn.ReLU(inplace=True)
        )
        self.channel_adjust = nn.Conv3d(inter_c, adjust_channel, 1, 1, padding=0, bias=True)
        self.upsample = nn.Upsample(scale_factor=up_scale, mode="trilinear")

    def forward(self, p_s, r_s):
        r_s1 = self.drop(self.maxp(r_s))
        merged_ = torch.cat((r_s1, p_s), dim=1)
        pool_sm_out = self.cnn_block(merged_)
        adjust_out1 = self.channel_adjust(pool_sm_out)
        adjust_out1_up_samp = self.upsample(adjust_out1)
        residual_sm_out = adjust_out1_up_samp + r_s
        return pool_sm_out, residual_sm_out

class Incre_MRRN_v2_3d(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(Incre_MRRN_v2_3d, self).__init__()
        self.CNN_block1 = CNN_block3d(n_channels, 32)
        self.RU1 = Residual_Unit3d(32, 32, 32)
        self.RU2 = Residual_Unit3d(32, 32, 32)
        self.RU3 = Residual_Unit3d(32, 32, 32)
        self.Pool_stream1 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.FRRU1 = FRRU3d(64, 64, 2, 32, 2)
        self.out_conv = nn.Conv3d(32, n_classes, 1, 1, bias=True)

    def forward(self, x):
        x1 = self.CNN_block1(x)
        x2 = self.RU1(x1)
        x3 = self.RU2(x2)
        x4 = self.RU3(x3)
        rs_2 = self.Pool_stream1(x4)
        rs_1 = x4
        rs_2, rs_1 = self.FRRU1(rs_2, rs_1)
        out = self.out_conv(rs_1)
        return out


# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class CNN_block3d(nn.Module):
#     """3D CNN Block with instance normalization and ReLU activation."""
#     def __init__(self, in_c, inter_c):
#         super(CNN_block3d, self).__init__()
#         self.conv = nn.Conv3d(in_c, inter_c, kernel_size=3, stride=1, padding=1, bias=True)
#         self.norm = nn.BatchNorm3d(inter_c)
#         self.activation = nn.ReLU(inplace=True)

#     def forward(self, x):
#         x = self.conv(x)
#         x = self.norm(x)
#         x = self.activation(x)
#         return x


# class Residual_Unit3d(nn.Module):
#     """Residual Block with CNN_block3d and skip connection."""
#     def __init__(self, in_c, inter_c):
#         super(Residual_Unit3d, self).__init__()
#         self.unit = CNN_block3d(in_c, inter_c)

#     def forward(self, x):
#         return x + self.unit(x)


# class FRRU3d(nn.Module):
#     """3D FRRU for multi-resolution reconstruction networks."""
#     def __init__(self, in_c, inter_c, up_scale, adjust_channel, max_p_size):
#         super(FRRU3d, self).__init__()
#         self.maxpool = nn.MaxPool3d(kernel_size=max_p_size)
#         self.dropout = nn.Dropout3d(p=0.5)
        
#         self.cnn_block = nn.Sequential(
#             nn.Conv3d(in_c, inter_c, kernel_size=3, stride=1, padding=1, bias=True),
#             nn.BatchNorm3d(inter_c),
#             nn.ReLU(inplace=True),
#             nn.Conv3d(inter_c, inter_c, kernel_size=3, stride=1, padding=1, bias=True),
#             nn.BatchNorm3d(inter_c),
#             nn.ReLU(inplace=True)
#         )
        
#         self.channel_adjust = nn.Conv3d(inter_c, adjust_channel, kernel_size=1, stride=1, padding=0, bias=True)
#         self.upsample = nn.Upsample(scale_factor=up_scale, mode="trilinear", align_corners=True)

#     def forward(self, p_s, r_s):
#         # Apply max-pooling and dropout on the high-resolution stream
#         r_s1 = self.dropout(self.maxpool(r_s))
        
#         # Concatenate down-sampled r_s with p_s
#         merged = torch.cat((r_s1, p_s), dim=1)
        
#         # Process merged features and adjust channels
#         pool_sm_out = self.cnn_block(merged)
#         adjust_out = self.channel_adjust(pool_sm_out)
        
#         # Upsample and add to the high-resolution stream (residual connection)
#         adjust_out_up = self.upsample(adjust_out)
#         residual_out = adjust_out_up + r_s
        
#         return pool_sm_out, residual_out


# class Incre_MRRN_v2_3d(nn.Module):
#     """Main Model with initial CNN block, residual units, pooling, FRRU, and output layer."""
#     def __init__(self, n_channels, n_classes):
#         super(Incre_MRRN_v2_3d, self).__init__()
        
#         # Initial CNN block and residual units
#         self.CNN_block1 = CNN_block3d(n_channels, 32)
#         self.RU1 = Residual_Unit3d(32, 32)
#         self.RU2 = Residual_Unit3d(32, 32)
#         self.RU3 = Residual_Unit3d(32, 32)
        
#         # Pooling layer for the lower-resolution stream
#         self.Pool_stream1 = nn.MaxPool3d(kernel_size=2)
        
#         # FRRU block for combining multi-resolution features
#         self.FRRU1 = FRRU3d(in_c=64, inter_c=64, up_scale=2, adjust_channel=32, max_p_size=2)
        
#         # Final output convolution to map to n_classes
#         self.out_conv = nn.Conv3d(32, n_classes, kernel_size=1, stride=1, bias=True)

#     def forward(self, x):
#         # Pass through initial CNN block and residual units
#         x1 = self.CNN_block1(x)
#         x2 = self.RU1(x1)
#         x3 = self.RU2(x2)
#         x4 = self.RU3(x3)
        
#         # Generate pooled and high-resolution streams
#         rs_2 = self.Pool_stream1(x4)
#         rs_1 = x4
        
#         # Apply FRRU to merge the streams
#         rs_2, rs_1 = self.FRRU1(rs_2, rs_1)
        
#         # Generate final output
#         out = self.out_conv(rs_1)
#         return out
