import torch


# def net_Y(h,y_tensor,model):
#     Y_sum = []
#     # Y_sum.append(Y_0)
#     for i in range(y_tensor.shape[0]-1):
#         K1 = model(y_tensor[i].unsqueeze(0))
#         K2 = model(y_tensor[i].unsqueeze(0)+0.5*h*K1)
#         K3 = model(y_tensor[i].unsqueeze(0)+0.5*h*K2)
#         K4 = model(y_tensor[i].unsqueeze(0)+h*K3)
#         Y = (y_tensor[i+1]-y_tensor[i]-((1/6)*h*(K1+2*K2+2*K2+K4)))
#         Y_sum.append(Y)   
#     Y = torch.stack(Y_sum)
#     return Y

# def net_Y(h,y_tensor,model):
#     Y_sum = []
#     # Y_sum.append(Y_0)
#     for i in range(y_tensor.shape[0]-1):
#         K1 = model(y_tensor[i].unsqueeze(0))
#         K2 = model(y_tensor[i].unsqueeze(0)+0.5*h*K1)
#         Y = (y_tensor[i+1]-y_tensor[i]-(h*(K2)))
#         Y_sum.append(Y)   
#     Y = torch.stack(Y_sum)
#     return Y

#######################################################################################################################

# def net_Y(h,y_tensor,model):
#     Y_sum = []
#     # Y_sum.append(Y_0)
#     for i in range(y_tensor.shape[0]-1):
#         K1 = model((1/2)*y_tensor[i].unsqueeze(0) + (1/2)*y_tensor[i+1].unsqueeze(0))
#         Y = (y_tensor[i+1]-y_tensor[i]-(h*(K1)))
#         Y_sum.append(Y)   
#     Y = torch.stack(Y_sum)
#     return Y

# def net_Y(h,y_tensor,model):
#     Y_sum = []
#     # Y_sum.append(Y_0)
#     for i in range(y_tensor.shape[0]-1):
#         K1 = model(y_tensor[i].unsqueeze(0) + y_tensor[i+1].unsqueeze(0))
#         K2 = model(y_tensor[i+1].unsqueeze(0))
#         Y = (y_tensor[i+1]-y_tensor[i]-((h/2)*(K1+K2)))
#         Y_sum.append(Y)   
#     Y = torch.stack(Y_sum)
#     return Y

#######################################################################################################################


# SMIRK2
def net_Y(h,y_tensor,model):
    Y_sum = []
    # sum_y_tensor = torch.sum(y_tensor, dim=0, keepdim=True)[:-1]
    # Y_sum.append(Y_0)
    Q1 = y_tensor[:-1]
    Q2 = y_tensor[1:]
    K1 = model((1/2)*Q1 + (1/2)*Q2)
    for i in range(y_tensor.shape[0]-1):
        # K1 = model((1/2)*y_tensor[i].unsqueeze(0) + (1/2)*y_tensor[i+1].unsqueeze(0))
        Y = (y_tensor[i+1]-y_tensor[i]-(h*(K1[i].unsqueeze(0))))
        Y_sum.append(Y)   
    Y = torch.stack(Y_sum)
    # Y = Y/sum_y_tensor
    return Y

#  MIRK(2,3)
# def net_Y(h,y_tensor,model):
#     Y_sum = []
#     # Y_sum.append(Y_0)
#     Q1 = y_tensor[:-1]
#     Q2 = y_tensor[1:]
#     K1 = model(Q2)
#     K2 = model((4/9)*Q1 + (5/9)*Q2-(2/9)*h*K1)
#     for i in range(y_tensor.shape[0]-1):
#         # K1 = model((1/2)*y_tensor[i].unsqueeze(0) + (1/2)*y_tensor[i+1].unsqueeze(0))
#         Y = (y_tensor[i+1]-y_tensor[i]-(((3/4)*h*(K1[i].unsqueeze(0)))+((1/4)*h*(K2[i].unsqueeze(0)))))
#         Y_sum.append(Y)   
#     Y = torch.stack(Y_sum)
#     return Y

# MIRK(3,4)
# def net_Y(h,y_tensor,model):
#     Y_sum = []
#     # Y_sum.append(Y_0)
#     Q1 = y_tensor[:-1]
#     Q2 = y_tensor[1:]
#     K1 = model(Q1)
#     K2 = model(Q2)
#     K3 = model((1/2)*Q1+(1/2)*Q2-(1/8)*h*K1-(1/8)*h*K2)
#     for i in range(y_tensor.shape[0]-1):
#         # K1 = model((1/2)*y_tensor[i].unsqueeze(0) + (1/2)*y_tensor[i+1].unsqueeze(0))
#         Y = (y_tensor[i+1]-y_tensor[i]-(((1/6)*h*(K1[i].unsqueeze(0)))+((1/6)*h*(K2[i].unsqueeze(0)))+((1/2)*h*(K3[i].unsqueeze(0)))))
#         Y_sum.append(Y)   
#     Y = torch.stack(Y_sum)
#     return Y

#######################################################################################################################

# def net_Y(h,y_tensor,model):
#     Y_sum = []
#     Q1 = y_tensor[:-1]
#     Q2 = y_tensor[1:]
#     # Y_sum.append(Y_0)
#     K1 = model(Q1 + Q2)
#     for i in range(y_tensor.shape[0]-1):
#         Y = (y_tensor[i+1]-y_tensor[i]-((h/2)*(K1[i].unsqueeze(0))))
#         Y_sum.append(Y)   
#     Y = torch.stack(Y_sum)
#     return Y

# def net_Y(h,y_tensor,model):
#     Y_sum = []
#     Q1 = y_tensor[:-1]
#     Q2 = y_tensor[1:]
#     # Y_sum.append(Y_0)
#     K1 = model(Q1)
#     K2 = model(Q2)
#     for i in range(y_tensor.shape[0]-1):
#         Y = (y_tensor[i+1]-y_tensor[i]-((h/3)*(K1[i].unsqueeze(0)+K2[i].unsqueeze(0))))
#         Y_sum.append(Y)   
#     Y = torch.stack(Y_sum)
#     return Y