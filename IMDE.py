import torch

def compute_jacobian(f, x , f_x):
    """
    计算函数 f 在输入 x 处的雅可比矩阵。
    :param f: 函数，接受输入 x 并返回输出。
    :param x: 输入张量，形状为 [batch_size, input_dim]。
    :return: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    """
    batch_size, input_dim = x.shape
    output_dim = f(x).shape[1]
    J = torch.zeros(batch_size, output_dim, input_dim)
    
    for i in range(output_dim):
        grad_output = torch.zeros_like(f_x)
        grad_output[:, i] = 1.0
        grad = torch.autograd.grad(f_x, x, grad_outputs=grad_output, create_graph=True)[0]
        J[:, i, :] = grad
    
    return J

def compute_hessian(f, x, f_x):
    """
    计算函数 f 在输入 x 处的海森矩阵。
    :param f: 函数，接受输入 x 并返回输出。
    :param x: 输入张量，形状为 [batch_size, input_dim]。
    :return: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    """
    batch_size, input_dim = x.shape
    output_dim = f(x).shape[1]
    H = torch.zeros(batch_size, output_dim, input_dim, input_dim)
    
    for i in range(output_dim):
        grad_output = torch.zeros_like(f_x)
        grad_output[:, i] = 1.0
        grad = torch.autograd.grad(f_x, x, grad_outputs=grad_output, create_graph=True)[0]
        
        for j in range(input_dim):
            grad2 = torch.autograd.grad(grad[:, j], x, grad_outputs=torch.ones_like(grad[:, j]), create_graph=True)[0]
            H[:, i, j, :] = grad2
    
    return H

### 3阶树
def compute_ddf(H_f, f_x):
    """
    计算 f''(f, f)。
    :param H_f: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim, _ = H_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                result[:, i] += H_f[:, i, k, l] * f_x[:, k] * f_x[:, l]
    
    return result

def compute_dfdff(J_f, f_x):
    """
    计算 f'f'f。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                result[:, i] += J_f[:, i, k] * J_f[:, k, l] * f_x[:, l]
    
    return result

# 4阶树

def compute_dddf(f, x, f_x):
    """
    计算函数 f 在输入 x 处的三阶导数。
    :param f: 函数，接受输入 x 并返回输出。
    :param x: 输入张量，形状为 [batch_size, input_dim]。
    :return: 三阶导数张量，形状为 [batch_size, output_dim, input_dim, input_dim, input_dim]。
    """
    batch_size, input_dim = x.shape
    output_dim = f(x).shape[1]
    third_derivative = torch.zeros(batch_size, output_dim, input_dim, input_dim, input_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        grad_output = torch.zeros_like(f_x)
        grad_output[:, i] = 1.0
        grad = torch.autograd.grad(f_x, x, grad_outputs=grad_output, create_graph=True)[0]
        
        for j in range(input_dim):  # 遍历第一个输入维度
            grad2 = torch.autograd.grad(grad[:, j], x, grad_outputs=torch.ones_like(grad[:, j]), create_graph=True)[0]
            
            for k in range(input_dim):  # 遍历第二个输入维度
                grad3 = torch.autograd.grad(grad2[:, k], x, grad_outputs=torch.ones_like(grad2[:, k]), create_graph=True)[0]
                third_derivative[:, i, j, k, :] = grad3
    
    return third_derivative



def compute_dddffff(third_derivative_f, f_x):
    """
    计算 f'''(f, f, f)。
    :param third_derivative_f: 三阶导数张量，形状为 [batch_size, output_dim, input_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim, _, _ = third_derivative_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    result[:, i] += third_derivative_f[:, i, k, l, m] * f_x[:, k] * f_x[:, l] * f_x[:, m]
    
    return result

def compute_dfddfff(J_f, H_f, f_x):
    """
    计算 f'f''(f, f)。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param H_f: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    result[:, i] += J_f[:, i, k] * H_f[:, k, l, m] * f_x[:, l] * f_x[:, m]
    
    return result

def compute_ddffdff(H_f, f_x, J_f):
    """
    计算 f''ff'f。
    :param H_f: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    result[:, i] += H_f[:, i, k, l] * f_x[:, k] * f_x[:, l] * J_f[:, m, i]
    
    return result

def compute_dfdfdfdf(J_f, f_x):
    """
    计算 f'f'f'f。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    result[:, i] += J_f[:, i, k] * J_f[:, k, l] * J_f[:, l, m] * f_x[:, m]
    
    return result

# 5阶树
def compute_ddddf(f, x, f_x):
    """
    计算函数 f 在输入 x 处的四阶导数。
    :param f: 函数，接受输入 x 并返回输出。
    :param x: 输入张量，形状为 [batch_size, input_dim]。
    :return: 四阶导数张量，形状为 [batch_size, output_dim, input_dim, input_dim, input_dim, input_dim]。
    """
    batch_size, input_dim = x.shape
    output_dim = f(x).shape[1]
    fourth_derivative = torch.zeros(batch_size, output_dim, input_dim, input_dim, input_dim, input_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        grad_output = torch.zeros_like(f_x)
        grad_output[:, i] = 1.0
        grad = torch.autograd.grad(f_x, x, grad_outputs=grad_output, create_graph=True)[0]
        
        for j in range(input_dim):  # 遍历第一个输入维度
            grad2 = torch.autograd.grad(grad[:, j], x, grad_outputs=torch.ones_like(grad[:, j]), create_graph=True)[0]
            
            for k in range(input_dim):  # 遍历第二个输入维度
                grad3 = torch.autograd.grad(grad2[:, k], x, grad_outputs=torch.ones_like(grad2[:, k]), create_graph=True)[0]
                
                for l in range(input_dim):  # 遍历第三个输入维度
                    grad4 = torch.autograd.grad(grad3[:, l], x, grad_outputs=torch.ones_like(grad3[:, l]), create_graph=True)[0]
                    fourth_derivative[:, i, j, k, l, :] = grad4
    
    return fourth_derivative

def compute_ddddfffff(fourth_derivative_f, f_x):
    """
    计算 f''''ffff。
    :param fourth_derivative_f: 四阶导数张量，形状为 [batch_size, output_dim, input_dim, input_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim, _, _, _ = fourth_derivative_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += fourth_derivative_f[:, i, k, l, m, p] * f_x[:, k] * f_x[:, l] * f_x[:, m] * f_x[:, p]
    
    return result

def compute_dddfdffff(third_derivative_f, J_f, f_x):
    """
    计算 f'''f'fff。
    :param third_derivative_f: 三阶导数张量，形状为 [batch_size, output_dim, input_dim, input_dim, input_dim]。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += (
                            third_derivative_f[:, i, k, l, m] * J_f[:, k, p] * f_x[:, l] * f_x[:, m] * f_x[:, p]
                        )
    
    return result

def compute_ddffddfff(H_f, f_x):
    """
    计算 f''ff''ff。
    :param H_f: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim, _ = H_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += (
                            H_f[:, i, k, l] * f_x[:, k] * H_f[:, l, m, p] * f_x[:, m] * f_x[:, p]
                        )
    
    return result


def compute_ddffdfdff(H_f, J_f, f_x):
    """
    计算 f''ff'f'f。
    :param H_f: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += (
                            H_f[:, i, k, l] * f_x[:, k] * J_f[:, l, m] * J_f[:, m, p] * f_x[:, p]
                        )
    
    return result

def compute_ddfdfdfff(H_f, J_f, f_x):
    """
    计算 f''f'f'ff。
    :param H_f: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += (
                            H_f[:, i, k, l] * J_f[:, k, m] * J_f[:, l, p] * f_x[:, m] * f_x[:, p]
                        )
    
    return result

def compute_dfdddffff(J_f, third_derivative_f, f_x):
    """
    计算 f'f'''fff。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param third_derivative_f: 三阶导数张量，形状为 [batch_size, output_dim, input_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += (
                            J_f[:, i, k] * third_derivative_f[:, k, l, m, p] * f_x[:, l] * f_x[:, m] * f_x[:, p]
                        )
    
    return result

def compute_dfddffdff(J_f, H_f, f_x):
    """
    计算 f'f''ff'f。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param H_f: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += (
                            J_f[:, i, k] * H_f[:, k, l, m] * f_x[:, l] * J_f[:, m, p] * f_x[:, p]
                        )
    
    return result

def compute_dfdfddfff(J_f, H_f, f_x):
    """
    计算 f'f'f''ff。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param H_f: 海森矩阵，形状为 [batch_size, output_dim, input_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += (
                            J_f[:, i, k] * J_f[:, k, l] * H_f[:, l, m, p] * f_x[:, m] * f_x[:, p]
                        )
    
    return result

def compute_dfdfdfdff(J_f, f_x):
    """
    计算 f'f'f'f'f。
    :param J_f: 雅可比矩阵，形状为 [batch_size, output_dim, input_dim]。
    :param f_x: 输出，形状为 [batch_size, input_dim]。
    :return: 结果张量，形状为 [batch_size, output_dim]。
    """
    batch_size, output_dim, input_dim = J_f.shape
    result = torch.zeros(batch_size, output_dim)
    
    for i in range(output_dim):  # 遍历每个输出维度
        for k in range(input_dim):  # 遍历第一个输入维度
            for l in range(input_dim):  # 遍历第二个输入维度
                for m in range(input_dim):  # 遍历第三个输入维度
                    for p in range(input_dim):  # 遍历第四个输入维度
                        result[:, i] += (
                            J_f[:, i, k] * J_f[:, k, l] * J_f[:, l, m] * J_f[:, m, p] * f_x[:, p]
                        )
    
    return result

