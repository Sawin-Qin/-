import numpy as np
import meshio
import matplotlib.pyplot as plt


class compute_the_solver:
    def __init__(self,file_name,E0,L,A,node_number,F):
        self.file_name = file_name
        self.E0 = E0
        self.L = L
        self.A = A
        self.node_number = node_number
        self.num_element = node_number - 1
        self.dx = L/self.num_element
        self.F = F

    def read_mesh(self):
        #本处为读取



        return

    def forward_solution(self,E):
        #本处的作用为根据网格信息进行相应的数据集的计算,  为将有限元从应力，物理的属性计算 应变情况
        K0 = np.zeros((self.node_number,self.node_number))            #本处为设置刚度矩阵
        for i in range(self.num_element):
            K0_element = (self.A/self.dx)*np.array([[1,-1],[-1,1]])
            K0[i:i+2,i:i+2] += K0_element
        K = E * K0                    #整体的刚度矩阵

        F_total = np.zeros(self.node_number)
        F_total[-1] = self.F

       # print("K:",K)
       # print("F_total:",F_total)

        U_result = np.zeros(self.node_number)
        U_result[1:] = np.linalg.solve(K[1:,1:],F_total[1:])
       # print(U_result)

        return U_result,K0   #本处返回的刚度矩阵是未乘弹性模量的


    def compute_objective_gradient(self,E,U_meas):
        #本处的相应的作用计算相应的数值计算  目标函数与其误差
        U_calc,K0 = self.forward_solution(E)
        r = U_meas - U_calc            #本处为计算残差向量
        J = np.sum(r**2)             #本处的作用为计算残差平方和

        #计算缩减矩阵
        r_reduce = r[1:]
        K_reduce = E * K0[1:,1:]
        U_reduce = U_calc[1:]

        K_inv = np.linalg.inv(K_reduce)

        dk_reduce = K0[1:,1:]

        term1 = np.dot(dk_reduce,U_reduce)
        term2 = np.dot(K_inv,term1)
        dJ_dE = 2 * np.dot(r_reduce.T,term2)
        '''
        print("K_inv:",K_inv)
        print("term1:",term1)
        print("term2:",term2)
        
        print("误差：",J)
        print("误差导出：",dJ_dE)
        '''

        return J,dJ_dE


    def gradient_descent(self,U_meas,alpha=1e26,tol=1e-9,max_iter=10000000):
        E = self.E0
        J_prev,dJ_dE = self.compute_objective_gradient(E,U_meas)
        E = E - alpha * dJ_dE
        print("初始值")
        print(J_prev,dJ_dE)
        print(self.E0,E)
        for i in range(max_iter):
            J_current,dJ_dE = self.compute_objective_gradient(E,U_meas)
            if abs(J_current-J_prev) < abs(0.00000000001 * J_current):
                print(abs(J_current-J_prev))

                print(f"第{i+1}次收敛")
                break
            E = E - alpha * dJ_dE

        # 4. 更新上一次的目标函数值，用于下次对比
            J_prev = J_current

            # 每100次迭代打印一次中间结果（监控收敛过程）
            if (i + 1) % 10 == 0:
                print(f"迭代{i + 1}次：E = {E:.2e}, J = {J_current:.2e},dJ_dE = {dJ_dE:.2e}")
        print(f"迭代{i + 1}次：E = {E:.2e}, J = {J_current:.2e},dJ_dE = {dJ_dE:.2e}")

        return E                               # 返回收敛后的最优E


    def pro_meas_data(self,E_true):

        U_result,K0 = self.forward_solution(E_true)
        print("标准值:",U_result)
        np.random.seed(42)
        noise = 5e-6 * np.random.randn(len(U_result))
        U_measure = U_result + noise

        return U_measure


if __name__ == "__main__":

    file_name = "1D_mesh.msh"
    L = 1.0  # 杆长1m
    A = 0.01  # 横截面积0.01m²
    F = 100000.0  # 右端点外力1000N
    node_number = 6  # 划分5个单元
    E_init = 4e12  # 真实弹性模量（用于生成"测量数据"）
    E_true = 2e10

    the_class = compute_the_solver(file_name,E_init,L,A,node_number,F)
    #U_result,K = the_class.forward_solution(E_true)
    U_measure = the_class.pro_meas_data(E_true)

    E_opt = the_class.gradient_descent(U_measure)

    '''
    nodes, quad_cells, num_elements = read_gmsh_file(the_file_name)
    print(nodes)
    print(quad_cells)
    print(num_elements)
    '''