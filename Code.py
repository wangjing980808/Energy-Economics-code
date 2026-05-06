import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity
import itertools
import os
from collections import defaultdict

def to_float_list(lst):
    result = []
    for item in lst:
        if isinstance(item, np.ndarray):
            if item.size == 1:
                result.append(float(item[0]))
            else:
                result.extend([float(x) for x in item])
        else:
            result.append(float(item))
    return result


class MarketClearingEngine:
    def __init__(self, beta=0.1, p_w=50.0):
        self.beta = beta
        self.p_w = p_w

    def clear(self, D_t, strategies):
        a_list = [a for a, _ in strategies]
        b_list = [b for _, b in strategies]
        inv_b_list = [1.0 / b for b in b_list]
        sum_inv_b = sum(inv_b_list)
        sum_a_div_b = sum(a / b for a, b in zip(a_list, b_list))

        p_t = (2 * D_t + sum_a_div_b) / sum_inv_b
        q_list = [
            (2 * D_t + sum_a_div_b - a_i * sum_inv_b) / (2 * b_i * sum_inv_b)
            for a_i, b_i in zip(a_list, b_list)
        ]
        return p_t, q_list
    def D_next(self,D_t,p_t,w_t):
        D_next = D_t - self.beta * ((p_t + w_t) - self.p_w)
        return D_next

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)

def load_model(model, path):
    if os.path.exists(path):
        model.load_state_dict(torch.load(path))
        # print(f"Loaded model from {path}")
    # else:
        # print(f"No existing model found at {path}, using new model.")
class CriticNet(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32):
        super(CriticNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        return self.net(x)

class BellmanCriticTrainer:
    def __init__(self, critic, gamma=0.95, lr=0.01, memory_len=5):
        self.critic = critic
        self.gamma = gamma
        self.memory_len = memory_len
        self.memory = []
        self.optimizer = optim.Adam(critic.parameters(), lr=lr)

    def store(self, x_t, x_t1, r_t):
        if len(self.memory) >= self.memory_len:
            self.memory.pop(0)
        # 转为 1D tensor（如果是 [1,1]，变成 [1]）
        x_t = x_t.view(-1).detach()
        x_t1 = x_t1.view(-1).detach()
        # 转为 float（r_t 可能是 ndarray、tensor 或 float）
        if isinstance(r_t, (torch.Tensor, np.ndarray)):
            r_t = float(r_t.squeeze())
        # 控制长度
        if len(self.memory) >= self.memory_len:
            self.memory.pop(0)
        self.memory.append((x_t, x_t1, r_t))

    def update(self):
        if len(self.memory) < self.memory_len:
            return 0.0
        x_t_batch = torch.stack([x for x, _, _ in self.memory])
        x_t1_batch = torch.stack([x1 for _, x1, _ in self.memory])
        r_batch = torch.tensor([[r] for _, _, r in self.memory], dtype=torch.float32)
        V_t = self.critic(x_t_batch)
        V_t1 = self.critic(x_t1_batch).detach()
        epsilon = r_batch + self.gamma * V_t1 - V_t
        loss = epsilon.pow(2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

def compute_qit(D_t, a, b, all_a, all_b, i):
    sum_inv_b = sum(1.0 / b_j for b_j in all_b)
    sum_a_div_b = sum(a_j / b_j for a_j, b_j in zip(all_a, all_b))
    q_it = (2 * D_t + sum_a_div_b - a / b * sum_inv_b) / (2 * b * sum_inv_b)
    return q_it

def compute_clearprice(D_t, all_a, all_b):
    inv_b_list = [1.0 / b for b in all_b]
    sum_inv_b = sum(inv_b_list)
    sum_a_div_b = sum(a / b for a, b in zip(all_a, all_b))
    p_t = (2 * D_t + sum_a_div_b) / sum_inv_b
    return p_t

def solve_actor_strategy(actor_net, critic_net, D_t, p_t, i, all_a, all_b,w_t,a,b,c,Pi, rho_t, Qit, gamma=0.95,lr=0.01, max_iter=100,penalty_weight=10,qtmax=10,beta=1,pw=20):
    w_t=w_t[0]
    x = torch.tensor(to_float_list([D_t,Qit,Pi]), dtype=torch.float32)
    with torch.no_grad():
        z_raw = actor_net(x)
    if z_raw.dim() == 2 and z_raw.shape[0] == 1:
        z_flat = z_raw.view(-1)
    elif z_raw.dim() == 1:
        z_flat = z_raw
    else:
        raise ValueError(f"actor_net output shape {z_raw.shape} not supported")
    z = torch.nn.Parameter(z_flat.clone().detach())  # 变为叶子张量 + 可训练
    optimizer = torch.optim.Adam([z], lr=lr)
    for _ in range(max_iter):
        a_i, b_i = z[0].item(), z[1].item()
        all_a[i] = a_i
        all_b[i] = b_i
        q_it = compute_qit(D_t, a_i, b_i, all_a, all_b, i)
        p_t=compute_clearprice(D_t, all_a, all_b)
        D_t1 = D_t-beta*((2*D_t + sum(a_j / b_j for a_j, b_j in zip(all_a, all_b)))/sum(1.0 / b_j for b_j in all_b) +w_t - pw)
        V_next = critic_net(torch.tensor(to_float_list([D_t1,rho_t*Qit,Pi]), dtype=torch.float32))
        reward = p_t*q_it-(0.5*a*q_it**2+b*q_it+c)+(Pi-p_t)*rho_t*Qit-penalty_weight*(q_it-qtmax)**2- penalty_weight * max(-q_it, 0) ** 2- penalty_weight * max(-p_t, 0) ** 2
        reward_tensor = torch.tensor(reward, dtype=torch.float32)
        objective = reward_tensor + gamma * V_next
        loss = -objective
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return z.detach().numpy()

def solve_NETactor_strategy(actor_net, critic_net, D_t, p_t, all_a, all_b,P, rho_t, Q, gamma=0.95,lr=0.01, max_iter=100,beta=1,pw=20,num_agents=5):
    x = torch.tensor(to_float_list([D_t, p_t,rho_t*np.sum(Q),np.mean(P)]), dtype=torch.float32).squeeze()
    z = actor_net(x).detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=lr)
    for _ in range(max_iter):
        w_t= z[0].item()
        D_t1 = D_t-beta*((2*D_t + sum(a_j / b_j for a_j, b_j in zip(all_a, all_b)))/sum(1.0 / b_j for b_j in all_b) +w_t - pw)
        V_next = critic_net(torch.tensor(to_float_list([D_t1, p_t,rho_t*np.sum(Q),np.mean(P)]), dtype=torch.float32).squeeze())
        reward = w_t * D_t -sum([(P[i] - p_t) * rho_t * Q[i] for i in range(num_agents)])
        reward_tensor = torch.tensor(reward, dtype=torch.float32)
        objective = reward_tensor + gamma * V_next
        loss = -objective
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return z.detach().numpy()

class ActorNet(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32, output_dim=2):
        super(ActorNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
            nn.Softplus()
        )
    def forward(self, x):
        return self.net(x)

class Agent:
    def __init__(self, id,Pi,Qi,qtmax,model_dir, gamma=0.95):
        self.id = id
        self.Pi=Pi
        self.Qi = Qi
        self.qtmax=qtmax
        self.model_dir = model_dir
        self.actor = ActorNet(input_dim=3, output_dim=2)
        self.critic = CriticNet(input_dim=3)
        load_model(self.actor, os.path.join(model_dir, f"actor_{id}.pt"))
        load_model(self.critic, os.path.join(model_dir, f"critic_{id}.pt"))
        self.critic_trainer = BellmanCriticTrainer(self.critic, gamma)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=0.01)

    def save(self):
        save_model(self.actor, os.path.join(self.model_dir, f"actor_{self.id}.pt"))
        save_model(self.critic, os.path.join(self.model_dir, f"critic_{self.id}.pt"))

    def act(self, D_t,Qi,Pi):
        x = torch.tensor(to_float_list([D_t,Qi,Pi]), dtype=torch.float32)
        return self.actor(x).detach().numpy()
    def cost_function(self,q, a=1.0, b=0.5, c=0.0):
        return 0.5 * a * q**2 + b * q + c

    def update_critic(self, D_t, D_next, reward,Qi,Pi,Qinext,Pinext):
        x_t = torch.tensor(to_float_list([D_t,Qi,Pi]), dtype=torch.float32)
        x_t1 = torch.tensor(to_float_list([D_next[0],Qinext,Pinext]), dtype=torch.float32)

        self.critic_trainer.store(x_t, x_t1, reward)
        return self.critic_trainer.update()

    def update_actor(self, D_t, p_t, all_a, all_b,w_t,a,b,c,Pi,rho_t,Qit,gamma,lr,max_iter,penalty_weight,qtmax,beta,pw):
        z_star = solve_actor_strategy(actor_net=self.actor, critic_net=self.critic, D_t=D_t, p_t=p_t, i=self.id,
                                      all_a=all_a, all_b=all_b,w_t=w_t,a=a,b=b,c=c,Pi=Pi, rho_t=rho_t, Qit=Qit,
                                      gamma=gamma,lr=lr, max_iter=max_iter,penalty_weight=penalty_weight,qtmax=qtmax,beta=beta,pw=pw)
        x = torch.tensor(to_float_list([D_t,rho_t*Qit,Pi]), dtype=torch.float32)
        pred = self.actor(x)
        loss = F.mse_loss(pred, torch.tensor(z_star, dtype=torch.float32))
        self.actor_optim.zero_grad()
        loss.backward()
        self.actor_optim.step()

class NETAgent:
    def __init__(self, P,Q,model_dir,gamma=0.95):
        self.P=P
        self.Q = Q
        self.model_dir = model_dir
        self.actor = ActorNet(input_dim=4,output_dim=1)
        self.critic = CriticNet(input_dim=4)
        load_model(self.actor, os.path.join(model_dir, f"net_actor.pt"))
        load_model(self.critic, os.path.join(model_dir, f"net_critic.pt"))
        self.critic_trainer = BellmanCriticTrainer(self.critic, gamma)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=0.01)
    def act(self, D_t,p_t,Q,P):
        x = torch.tensor(to_float_list([D_t,p_t,Q,P]), dtype=torch.float32).squeeze()
        return self.actor(x).detach().numpy()
    def save(self):
        save_model(self.actor, os.path.join(self.model_dir, f"net_actor.pt"))
        save_model(self.critic, os.path.join(self.model_dir, f"net_critic.pt"))
    def update_critic(self, D_t, p_t, D_next, reward,Q,P):
        x_t = torch.tensor(to_float_list([D_t, p_t,Q,P]), dtype=torch.float32)
        x_t1 = torch.tensor(to_float_list([D_next[0], p_t,Q,P]), dtype=torch.float32)
        self.critic_trainer.store(x_t, x_t1, reward[0])
        return self.critic_trainer.update()
    def update_actor(self, D_t, p_t, all_a, all_b,P,rho_t,Q,gamma,lr,max_iter,beta,pw,num_agents):
        z_star = solve_NETactor_strategy(actor_net=self.actor, critic_net=self.critic, D_t=D_t, p_t=p_t,
                                         all_a=all_a, all_b=all_b,P=P, rho_t=rho_t, Q=Q, gamma=gamma,
                                         lr=lr, max_iter=max_iter,beta=beta,pw=pw,num_agents=num_agents)
        x = torch.tensor(to_float_list([D_t, p_t,rho_t*np.sum(Q),np.mean(P)]), dtype=torch.float32).squeeze()
        pred = self.actor(x)
        loss = F.mse_loss(pred, torch.tensor(z_star, dtype=torch.float32))
        self.actor_optim.zero_grad()
        loss.backward()
        self.actor_optim.step()

def clean_nested_dict_arrays(obj):
    if isinstance(obj, dict):
        return {k: clean_nested_dict_arrays(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_nested_dict_arrays(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        if obj.size == 1:
            return obj.item()  # 标量
        else:
            return obj.tolist()  # 多元素 array → list
    elif isinstance(obj, (np.float32, np.float64, np.int32, np.int64)):
        return obj.item()
    else:
        return obj
def simulate(P,Q,beta,pw,qtmax,rho_t,a,b,c,num_agents, num_days,penalty_weight,dt,model_dir):
    agents = [Agent(id=i,Pi=P[i],Qi=Q[i],qtmax=qtmax[i],model_dir=model_dir) for i in range(num_agents)]
    NETagent=NETAgent(P=P,Q=Q,model_dir=model_dir)
    market = MarketClearingEngine(beta=beta, p_w=pw)
    D_t = dt
    netdict={}
    netdict["P"]=P
    netdict["Q"]=Q
    w=[]
    netV=[]
    gendict={}
    name = ["g" + str(i) for i in range(num_agents)]
    information={"price":[],"demand":[]}
    for i in range(len(name)):
        gendict[name[i]]={"P":P[i],"Q":Q[i],"a":[],"b":[],"V":[],"q":[]}
    for day in range(num_days):
        # print(day)
        a_list, b_list = [], []
        for k,agent in enumerate(agents):
            ab=agent.act(D_t,rho_t[day]*Q[k],P[k]).squeeze()
            a_i=ab[0]
            b_i = ab[1]
            gendict["g"+str(k)]["a"].append(a_i)
            gendict["g" + str(k)]["b"].append(a_i)
            a_list.append(a_i)
            b_list.append(b_i)
        strategies = list(zip(a_list, b_list))
        p_t, q_list = market.clear(D_t, strategies)
        w_t=NETagent.act(D_t,p_t,rho_t[day]*np.sum(Q),np.mean(P))
        w.append(w_t)
        D_next=market.D_next(D_t,p_t,w_t)
        information["price"].append(p_t)
        information["demand"].append(D_next)
        for i, agent in enumerate(agents):
            q_it = q_list[i]
            gendict["g" + str(i)]["q"].append(q_it)
            reward =p_t *q_it - agent.cost_function(q_it) + (agent.Pi - p_t) * rho_t[day] * agent.Qi-penalty_weight * (q_it- agent.qtmax[day]) ** 2- penalty_weight * max(-q_it, 0) ** 2
            gendict["g" + str(i)]["V"].append(reward)
            if day >= num_days - 1:
                rho_tneat = 0
            else:
                rho_tneat = rho_t[day + 1]
            agent.update_critic(D_t, D_next, reward,rho_t[day]*Q[i],P[i],rho_tneat*Q[i],P[i])
            agent.update_actor(D_t, p_t, a_list.copy(), b_list.copy(),w_t,a[i,day],b[i,day],c[i,day],Pi=P[i],rho_t=rho_t[day],Qit=Q[i],gamma=0.95,lr=0.01,max_iter=500,penalty_weight=penalty_weight,qtmax=qtmax[i,day],beta=beta,pw=pw)
        NETreward=D_t*w_t-sum([(P[i]-p_t)*rho_t[day]*Q[i] for i in range(num_agents)])
        netV.append(NETreward)
        NETagent.update_critic(D_t,p_t,D_next,NETreward,rho_t[day]*np.sum(Q),np.mean(P))
        NETagent.update_actor(D_t, p_t, a_list.copy(), b_list.copy(),P,rho_t[day],Q,gamma=0.95,lr=0.01,max_iter=500,beta=beta,pw=pw,num_agents=num_agents)
        D_t = D_next
    netdict["w"]=w
    netdict["V"] = netV
    netdict=clean_nested_dict_arrays(netdict)
    gendict = clean_nested_dict_arrays(gendict)
    information = clean_nested_dict_arrays(information)
    for agent in agents:
        agent.save()
    NETagent.save()
    return netdict,gendict,information

#
class ICNNLayer(nn.Module):
    def __init__(self, input_dim, output_dim, nonneg=True):
        super().__init__()
        self.Wz = nn.Parameter(torch.randn(output_dim, input_dim))
        self.Wh = nn.Parameter(torch.randn(output_dim, output_dim))
        self.b = nn.Parameter(torch.zeros(output_dim))
        self.nonneg = nonneg

    def forward(self, x, h=None):
        Wz = torch.abs(self.Wz) if self.nonneg else self.Wz
        z = F.linear(x, Wz, self.b)
        if h is not None:
            z += F.linear(h, self.Wh)
        return F.softplus(z)
# ===== ICNN Model =====
class ICNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(ICNNLayer(input_dim, hidden_dims[0]))
        for i in range(1, len(hidden_dims)):
            self.layers.append(ICNNLayer(input_dim, hidden_dims[i]))
        self.Wz_out = nn.Parameter(torch.abs(torch.randn(output_dim, input_dim)))
        self.Wh_out = nn.Parameter(torch.randn(output_dim, hidden_dims[-1]))
        self.b_out = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x):
        h = None
        for layer in self.layers:
            h = layer(x, h)
        return F.linear(x, torch.abs(self.Wz_out)) + F.linear(h, self.Wh_out) + self.b_out

def transform_raw_data(raw_data):
    result = defaultdict(list)
    for snapshot in raw_data:
        for g_key, g_data in snapshot.items():
            transformed = {
                'P': g_data.get('P'),
                'Q': g_data.get('Q'),
                'a': g_data.get('a', []),
                'b': g_data.get('b', []),
                'V': g_data.get('V', [])
            }
            result[g_key].append(transformed)
    return dict(result)

class PowerDataset(Dataset):
    def __init__(self, data_dict):
        self.samples = []
        for subject, entries in data_dict.items():
            for d in entries:
                x = torch.tensor([d['P'], d['Q']], dtype=torch.float32)
                traj = torch.tensor([v for ab in zip(d['a'], d['b']) for v in ab], dtype=torch.float32)
                value = torch.tensor(d['V'], dtype=torch.float32)
                self.samples.append((subject, x, traj, value))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]

# ==== 数据集类 ====
class GridDataset(Dataset):
    def __init__(self, grid_data_dict):
        self.samples = []
        for turn, values in grid_data_dict.items():
            P, Q, w_seq, V_seq = values["P"], values["Q"], values["w"], values["V"]
            for w, v in zip(w_seq, V_seq):
                x = np.concatenate([P, Q])  # 输入向量 [P0..P3, Q0..Q3]
                self.samples.append((torch.tensor(x, dtype=torch.float32),
                                     torch.tensor([w], dtype=torch.float32),
                                     torch.tensor([v], dtype=torch.float32)))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]

# ==== 联合训练函数 ====
def train_grid_icnn(grid_data,num_agents,save_dir, hidden=[16, 16], epochs=500, batch_size=16, lr=1e-3, lambda1=1.0, lambda2=1.0,model_name='grid'):
    dataset = GridDataset(grid_data)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    os.makedirs(save_dir, exist_ok=True)
    policy_path = os.path.join(save_dir, f'{model_name}_policy.pt')
    value_path = os.path.join(save_dir, f'{model_name}_value.pt')

    policy_net = ICNN(num_agents*2, 1, hidden)
    value_net = ICNN(num_agents*2, 1, hidden)

    if os.path.exists(policy_path):
        policy_net.load_state_dict(torch.load(policy_path))
        # print("Loaded existing policy_net parameters.")
    if os.path.exists(value_path):
        value_net.load_state_dict(torch.load(value_path))
        # print("Loaded existing value_net parameters.")
    optimizer = torch.optim.Adam(list(policy_net.parameters()) + list(value_net.parameters()), lr=lr)

    loss_record = []
    for epoch in range(epochs):
        total_loss = 0
        for x_batch, w_true, v_true in loader:
            w_pred = policy_net(x_batch)
            v_pred = value_net(x_batch)
            loss1 = F.mse_loss(w_pred, w_true)
            loss2 = F.mse_loss(v_pred, v_true)
            loss = lambda1 * loss1 + lambda2 * loss2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        loss_record.append(total_loss)
    torch.save(policy_net.state_dict(), policy_path)
    torch.save(value_net.state_dict(), value_path)
    return policy_net, value_net, loss_record
def train_joint_icnn(subject, loader,Day,save_dir, hidden=[16, 16], epochs=500, lr=1e-3, lambda1=1.0, lambda2=1.0):
    os.makedirs(save_dir, exist_ok=True)
    policy_path = os.path.join(save_dir, f'{subject}_policy.pt')
    value_path = os.path.join(save_dir, f'{subject}_value.pt')

    policy_net = ICNN(2, Day*2, hidden)
    value_net = ICNN(2, Day, hidden)
    if os.path.exists(policy_path):
        policy_net.load_state_dict(torch.load(policy_path))
        # print(f"[{subject}] Loaded existing policy_net parameters.")
    if os.path.exists(value_path):
        value_net.load_state_dict(torch.load(value_path))
        # print(f"[{subject}] Loaded existing value_net parameters.")
    optimizer = torch.optim.Adam(list(policy_net.parameters()) + list(value_net.parameters()), lr=lr)
    loss_record = []
    for epoch in range(epochs):
        total_loss = 0.0
        for sid, x, traj_true, value_true in loader:
            if sid[0] != subject:
                continue
            x = x.squeeze()
            traj_true = traj_true.squeeze()
            value_true = value_true.squeeze()

            traj_pred = policy_net(x)
            value_pred = value_net(x)

            loss1 = F.mse_loss(traj_pred, traj_true)
            loss2 = F.mse_loss(value_pred, value_true)
            loss = lambda1 * loss1 + lambda2 * loss2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        loss_record.append(total_loss)
    torch.save(policy_net.state_dict(), policy_path)
    torch.save(value_net.state_dict(), value_path)
    return policy_net, value_net
#

def update_generator(i, A_G, B_G, P_Ti, Q_Ti, lambda_P, lambda_Q, rho,P_min, P_max,Q_min, Q_max,penalty_weight,vnet):
    A_iG = torch.tensor(1.0, requires_grad=True)
    B_iG = torch.tensor(1.0, requires_grad=True)
    model =vnet
    optimizer = optim.Adam([A_iG, B_iG], lr=0.05)
    for _ in range(100):
        optimizer.zero_grad()
        denom = B_iG + B_G
        P_G = (A_G - A_iG) / denom
        Q_G = (A_iG * B_G + A_G * B_iG) / denom
        f_loss = model(torch.stack([P_G, Q_G]))
        f_loss=f_loss.sum()
        aug = lambda_P * (P_G - P_Ti) + lambda_Q * (Q_G - Q_Ti)
        aug += (rho / 2) * ((P_G - P_Ti)**2 + (Q_G - Q_Ti)**2)
        constraint_penalty = penalty_weight * (
            torch.relu(P_min - P_G) ** 2 + torch.relu(P_G - P_max) ** 2 +
            torch.relu(Q_min - Q_G) ** 2 + torch.relu(Q_G - Q_max) ** 2
        )
        loss = f_loss + aug + constraint_penalty
        loss.backward()
        optimizer.step()
    return A_iG.detach(), B_iG.detach(), P_G.detach(), Q_G.detach()

def update_grid_company(A_iG_list, B_iG_list, P_G_list, Q_G_list, lambda_P_list, lambda_Q_list, rho,Pz_min,Pz_max,Qz_min,Qz_max,penalty_weight,vnet):
    N = len(A_iG_list)
    A_Gi = [torch.tensor(2.0, requires_grad=True) for _ in range(N)]
    B_Gi = [torch.tensor(1.0, requires_grad=True) for _ in range(N)]
    model = vnet
    model.eval()
    optimizer = optim.Adam(A_Gi + B_Gi, lr=0.05)

    for _ in range(100):
        optimizer.zero_grad()
        total_loss = 0
        P=[]
        Q=[]
        for i in range(N):
            denom = B_iG_list[i] + B_Gi[i]
            P_T = (A_Gi[i] - A_iG_list[i]) / denom
            Q_T = (A_iG_list[i] * B_Gi[i] + A_Gi[i] * B_iG_list[i]) / denom
            P.append(P_T)
            Q.append(Q_T)
            constraint_penalty_P = penalty_weight * (torch.relu(Pz_min - P_T) ** 2 + torch.relu(P_T - Pz_max) ** 2)
            penalty = -lambda_P_list[i] * P_T - lambda_Q_list[i] * Q_T
            aug_term = (rho / 2) * ((P_G_list[i] - P_T)**2 + (Q_G_list[i] - Q_T)**2)
            total_loss += penalty + aug_term+constraint_penalty_P
        constraint_penalty_Q = penalty_weight * (torch.relu(Qz_min - torch.stack(Q).sum()) ** 2 + torch.relu(torch.stack(Q).sum() - Qz_max) ** 2)
        X=P+Q
        f_loss = model(torch.stack(X))
        f_loss=f_loss.sum()
        total_loss +=f_loss+constraint_penalty_Q
        total_loss.backward()
        optimizer.step()
    # 输出每个 i 的 A_Gi, B_Gi
    A_Gi_detach = [a.detach() for a in A_Gi]
    B_Gi_detach = [b.detach() for b in B_Gi]
    return A_Gi_detach, B_Gi_detach

def run_admm(model,gen_Prange,gen_Qrange,grid_Prange,grid_Qrange,penalty_weight,N=5, rho=1.0, max_iter=10):
    A_iG = [torch.tensor(1.0) for _ in range(N)]
    B_iG = [torch.tensor(1.0) for _ in range(N)]
    A_G = [torch.tensor(1.0) for _ in range(N)]
    B_G = [torch.tensor(1.0) for _ in range(N)]
    lambda_P = [0.0 for _ in range(N)]
    lambda_Q = [0.0 for _ in range(N)]
    P_G, Q_G, P_T, Q_T = [0.0]*N, [0.0]*N, [0.0]*N, [0.0]*N
    gennet=[model["g"+str(i)][1] for i in range(N)]
    gridvnet=model["grid"][1]
    for _ in range(max_iter):
        for i in range(N):
            P_min=gen_Prange[i,0]
            P_max=gen_Prange[i,1]
            Q_min=gen_Qrange[i,0]
            Q_max=gen_Qrange[i,1]
            A_iG[i], B_iG[i], P_G[i], Q_G[i] = update_generator(i, A_G[i], B_G[i], P_T[i], Q_T[i], lambda_P[i], lambda_Q[i], rho,P_min, P_max,Q_min, Q_max,penalty_weight,gennet[i])
        Pz_min=grid_Prange[0]
        Pz_max=grid_Prange[1]
        Qz_min=grid_Qrange[0]
        Qz_max=grid_Qrange[1]
        A_Gi, B_Gi = update_grid_company(A_iG, B_iG, P_G, Q_G, lambda_P, lambda_Q, rho,Pz_min,Pz_max,Qz_min,Qz_max,penalty_weight,gridvnet)
        for i in range(N):
            denom = B_iG[i] + B_Gi[i]
            P_T[i] = (A_Gi[i] - A_iG[i]) / denom
            Q_T[i] = (A_iG[i] * B_Gi[i] + A_Gi[i] * B_iG[i]) / denom
            lambda_P[i] += rho * (P_G[i] - P_T[i])
            lambda_Q[i] += rho * (Q_G[i] - Q_T[i])
        A_G=A_Gi
        B_G=B_Gi
    return {
        'P_G': P_G, 'Q_G': Q_G, 'P_T': P_T, 'Q_T': Q_T,
        'A_iG': A_iG, 'B_iG': B_iG, 'A_G': A_Gi, 'B_G': B_Gi,
        'lambda_P': lambda_P, 'lambda_Q': lambda_Q
    }
def sample_marginal_kde(data_array, num_samples=100, bandwidth=0.03, clip_min=None, clip_max=None, seed=None):
    """
    对每一维单独拟合KDE并采样，支持逐维clip

    参数:
        data_array: shape [n_samples, n_dim] 的 np.ndarray
        num_samples: 每维采样数量（将拼成 num_samples × n_dim）
        bandwidth: KDE带宽（对所有维度一致）
        clip_min: list 或 array，长度 = n_dim
        clip_max: list 或 array，长度 = n_dim
        seed: 随机种子

    返回:
        samples: shape = [num_samples, n_dim]
    """
    if seed is not None:
        np.random.seed(seed)
    if data_array.ndim == 1:
        data_array = data_array.reshape(-1, 1)
    n_dim = data_array.shape[1]

    if clip_min is None:
        clip_min = [0.0] * n_dim
    if clip_max is None:
        clip_max = [1.0] * n_dim

    clip_min = np.array(clip_min)
    clip_max = np.array(clip_max)

    samples = np.zeros((num_samples, n_dim))
    for i in range(n_dim):
        kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
        kde.fit(data_array[:, i:i + 1])
        sample_i = kde.sample(num_samples).flatten()
        sample_i = np.clip(sample_i, clip_min[i], clip_max[i])
        samples[:, i] = sample_i
    return samples
def append_market_data(df, data, turn=None):
    row = {f'{k}{i}': v for k, lst in data.items() for i, v in enumerate(lst)}
    if turn is not None:
        row['turn'] = turn
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def append_subject_data_to_df(df, data_dict, turn=None):
    row = {}
    for gid, info in data_dict.items():
        row[f'{gid}_P'] = info['P']
        row[f'{gid}_Q'] = info['Q']
        for i, v in enumerate(info['a']):
            row[f'{gid}_a{i}'] = v
        for i, v in enumerate(info['b']):
            row[f'{gid}_b{i}'] = v
        for i, v in enumerate(info['V']):
            row[f'{gid}_V{i}'] = v
        for i, v in enumerate(info['q']):
            row[f'{gid}_q{i}'] = v
    if turn is not None:
        row['turn'] = turn
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)

def append_market_price_demand(df, data, turn=None):
    row = {}
    for i, v in enumerate(data['price']):
        row[f'price{i}'] = v
    for i, v in enumerate(data['demand']):
        row[f'demand{i}'] = v
    if turn is not None:
        row['turn'] = turn
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)

def append_tensor_data_to_df(df, data_dict, turn=None):
    row = {}
    for key, tensor_list in data_dict.items():
        for i, val in enumerate(tensor_list):
            row[f'{key}{i}'] = val.item()  # 从 tensor 提取数值
    if turn is not None:
        row['turn'] = turn
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)

if __name__ == "__main__":

    WG=[0.25,0.5,1,1.5,2]
    SG=[10,12,16,18,20]
    use=[100,250,300,350,400]
    mingan=[0.5,1,1.5,2,2.5]
    case={}
    case["WG-user"]=list(itertools.product(WG, use))
    case["SG-user"]=list(itertools.product(SG, use))
    case["用电敏感度"]=mingan
    X=["WG-user","SG-user","用电敏感度"]
    for cc in X:
        if cc=="WG-user":
            VV=case["WG-user"]
            path = "E:\随机优化\风电用户\数据保存\\"
            path2 = "E:\随机优化\风电用户\网络参数\\"
            for ame in VV:
                df_excel = pd.read_excel(path+"月度GWH3A.xlsx")
                df_excel[["WG1", "WG2"]] = df_excel[["WG1", "WG2"]]*ame[0]
                usercase = "用电"+str(ame[1])
                beta=0.5
                K=100
                num_days=12
                num_agents=5
                samplenum=50
                P=np.random.uniform(200,500,size=(samplenum,num_agents))/K
                QQ = df_excel[["WG1", "WG2", "SG", "TEG1", "TEG2", ]].sum().values
                Q= np.array([[np.random.uniform(0,QQ[i]) for i in range(5)] for j in range(samplenum)])/K
                pw=500/K
                qtmax=df_excel[["WG1","WG2","SG","TEG1","TEG2",]].values.T
                A=df_excel["用电"].values
                rho_t=A/np.sum(A)
                a=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[20]*num_days,[20]*num_days])
                b=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[0.01]*num_days,[0.01]*num_days])
                c=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[0]*num_days,[0]*num_days])
                gen_Prange=np.array([[0,500],[0,500],[0,500],[0,500],[0,500]])/K
                gen_Qrange=np.array([[0,QQ[0]],[0,QQ[1]],[0,QQ[2]],[0,QQ[3]],[0,QQ[4]]])/K
                grid_Prange=np.array([0,500])/K
                grid_Qrange=np.array([0,df_excel[usercase].sum()])/K
                penalty_weight=1000
                for lun in range(100):
                    print("情景", ame,"总轮次",lun)
                    grid_data= {}
                    gen_data=[]
                    all_netdata = pd.DataFrame()
                    all_gendata= pd.DataFrame()
                    all_information= pd.DataFrame()
                    for tun in range(samplenum):
                        print("现货市场训练",tun)
                        netdict,gendict,information=simulate(P[tun],Q[tun],beta,pw,qtmax,rho_t,a,b,c,num_agents=num_agents, num_days=num_days,penalty_weight=penalty_weight,dt=df_excel[usercase].mean()/K,model_dir=path2)
                        all_netdata = append_market_data(all_netdata, netdict, turn=tun)
                        all_gendata = append_subject_data_to_df(all_gendata, gendict, turn=tun)
                        all_information=append_market_price_demand(all_information, information, turn=tun)
                        grid_data["Turn"+str(tun)]=netdict
                        gen_data.append(gendict)
                    all_netdata.to_excel(path+"风"+str(ame[0])+"用"+str(ame[1])+"电网企业"+str(lun)+".xlsx")
                    all_gendata.to_excel(path+"风"+str(ame[0])+"用"+str(ame[1])+"发电企业"+str(lun)+".xlsx")
                    all_information.to_excel(path+"风"+str(ame[0])+"用"+str(ame[1])+"出清"+str(lun)+".xlsx")
                    gendataset = transform_raw_data(gen_data)
                    dataset = PowerDataset(gendataset)
                    loader = DataLoader(dataset, batch_size=16, shuffle=True)
                    inversnet={}
                    print("逆优化训练开始")
                    for subject in gendataset.keys():
                        genpolicy_net, genvalue_net=train_joint_icnn(subject, loader,Day=num_days,save_dir=path2)
                        inversnet[subject]=(genpolicy_net, genvalue_net)
                    gridpolicy_net, gridvalue_net, loss_record=train_grid_icnn(grid_data,num_agents,save_dir=path2)
                    inversnet["grid"]=(gridpolicy_net, gridvalue_net)
                    print("逆优化训练完成")
                    Plist=[]
                    Qlist=[]
                    MID= pd.DataFrame()
                    for tun in range(samplenum):
                        print("ADMM优化",tun)
                        result = run_admm(inversnet,gen_Prange,gen_Qrange,grid_Prange,grid_Qrange,penalty_weight,N=5, rho=0.98, max_iter=100)
                        P_T = np.array([t.item() for t in result['P_T']])
                        Q_T = np.array([t.item() for t in result['Q_T']])
                        MID= append_tensor_data_to_df(MID, result, turn=tun)
                        Plist.append(P_T)
                        Qlist.append(Q_T)
                    print("ADMM优化完成")
                    MID.to_excel(path+"风"+str(ame[0])+"用"+str(ame[1])+"中长期"+str(lun)+".xlsx")
                    P_all = np.vstack(Plist)  # shape [3, 3]
                    Q_all = np.vstack(Qlist)  # shape [3, 3]
                    P_min =gen_Prange[:,0]
                    P_max = gen_Prange[:,1]
                    Q_min =gen_Qrange[:,0]
                    Q_max = gen_Qrange[:,1]
                    P = sample_marginal_kde(P_all, num_samples=samplenum, bandwidth=0.03, clip_min=P_min, clip_max=P_max)
                    Q = sample_marginal_kde(Q_all, num_samples=samplenum, bandwidth=0.03, clip_min=Q_min, clip_max=Q_max)
        elif cc=="SG-user":
            path = "E:\随机优化\光伏用户\数据保存\\"
            path2 = "E:\随机优化\光伏用户\网络参数\\"
            VV=case["SG-user"]
            for ame in VV:
                df_excel = pd.read_excel(path+"月度GWH3A.xlsx")
                df_excel["SG"]= df_excel["SG"]*ame[0]
                usercase = "用电"+str(ame[1])
                beta=0.5
                K=100
                num_days=12
                num_agents=5
                samplenum=50
                P=np.random.uniform(200,500,size=(samplenum,num_agents))/K
                QQ = df_excel[["WG1", "WG2", "SG", "TEG1", "TEG2", ]].sum().values
                Q= np.array([[np.random.uniform(0,QQ[i]) for i in range(5)] for j in range(samplenum)])/K
                pw=500/K
                qtmax=df_excel[["WG1","WG2","SG","TEG1","TEG2",]].values.T
                A=df_excel["用电"].values
                rho_t=A/np.sum(A)
                a=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[20]*num_days,[20]*num_days])
                b=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[0.01]*num_days,[0.01]*num_days])
                c=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[0]*num_days,[0]*num_days])
                gen_Prange=np.array([[0,500],[0,500],[0,500],[0,500],[0,500]])/K
                gen_Qrange=np.array([[0,QQ[0]],[0,QQ[1]],[0,QQ[2]],[0,QQ[3]],[0,QQ[4]]])/K
                grid_Prange=np.array([0,500])/K
                grid_Qrange=np.array([0,df_excel[usercase].sum()])/K
                penalty_weight=1000
                for lun in range(100):
                    print("情景", ame, "总轮次", lun)
                    grid_data= {}
                    gen_data=[]
                    all_netdata = pd.DataFrame()
                    all_gendata= pd.DataFrame()
                    all_information= pd.DataFrame()
                    for tun in range(samplenum):
                        print("现货市场训练", tun)
                        netdict,gendict,information=simulate(P[tun],Q[tun],beta,pw,qtmax,rho_t,a,b,c,num_agents=num_agents, num_days=num_days,penalty_weight=penalty_weight,dt=df_excel[usercase].mean()/K,model_dir=path2)
                        all_netdata = append_market_data(all_netdata, netdict, turn=tun)
                        all_gendata = append_subject_data_to_df(all_gendata, gendict, turn=tun)
                        all_information=append_market_price_demand(all_information, information, turn=tun)
                        grid_data["Turn"+str(tun)]=netdict
                        gen_data.append(gendict)
                    all_netdata.to_excel(path+"光"+str(ame[0])+"用"+str(ame[1])+"电网企业"+str(lun)+".xlsx")
                    all_gendata.to_excel(path+"光"+str(ame[0])+"用"+str(ame[1])+"发电企业"+str(lun)+".xlsx")
                    all_information.to_excel(path+"光"+str(ame[0])+"用"+str(ame[1])+"出清"+str(lun)+".xlsx")
                    gendataset = transform_raw_data(gen_data)
                    dataset = PowerDataset(gendataset)
                    loader = DataLoader(dataset, batch_size=16, shuffle=True)
                    inversnet={}
                    print("逆优化训练开始")
                    for subject in gendataset.keys():
                        genpolicy_net, genvalue_net=train_joint_icnn(subject, loader,Day=num_days,save_dir=path2)
                        inversnet[subject]=(genpolicy_net, genvalue_net)
                    gridpolicy_net, gridvalue_net, loss_record=train_grid_icnn(grid_data,num_agents,save_dir=path2)
                    inversnet["grid"]=(gridpolicy_net, gridvalue_net)
                    print("逆优化训练完成")
                    Plist=[]
                    Qlist=[]
                    MID= pd.DataFrame()
                    for tun in range(samplenum):
                        print("ADMM优化", tun)
                        result = run_admm(inversnet,gen_Prange,gen_Qrange,grid_Prange,grid_Qrange,penalty_weight,N=5, rho=0.99, max_iter=100)
                        P_T = np.array([t.item() for t in result['P_T']])
                        Q_T = np.array([t.item() for t in result['Q_T']])
                        MID= append_tensor_data_to_df(MID, result, turn=tun)
                        Plist.append(P_T)
                        Qlist.append(Q_T)
                    print("ADMM优化完成")
                    MID.to_excel(path+"光"+str(ame[0])+"用"+str(ame[1])+"中长期"+str(lun)+".xlsx")
                    P_all = np.vstack(Plist)  # shape [3, 3]
                    Q_all = np.vstack(Qlist)  # shape [3, 3]
                    P_min =gen_Prange[:,0]
                    P_max = gen_Prange[:,1]
                    Q_min =gen_Qrange[:,0]
                    Q_max = gen_Qrange[:,1]
                    P = sample_marginal_kde(P_all, num_samples=samplenum, bandwidth=0.03, clip_min=P_min, clip_max=P_max)
                    Q = sample_marginal_kde(Q_all, num_samples=samplenum, bandwidth=0.03, clip_min=Q_min, clip_max=Q_max)
        else:
            path = "E:\随机优化\用电敏感度\数据保存\\"
            path2 = "E:\随机优化\用电敏感度\网络参数\\"
            VV = case["用电敏感度"]
            for ame in VV:
                df_excel = pd.read_excel(path+"月度GWH3A.xlsx")
                usercase = "用电100"
                beta=ame
                K=100
                num_days=12
                num_agents=5
                samplenum=50
                P=np.random.uniform(200,500,size=(samplenum,num_agents))/K
                QQ = df_excel[["WG1", "WG2", "SG", "TEG1", "TEG2", ]].sum().values
                Q= np.array([[np.random.uniform(0,QQ[i]) for i in range(5)] for j in range(samplenum)])/K
                pw=500/K
                qtmax=df_excel[["WG1","WG2","SG","TEG1","TEG2",]].values.T
                A=df_excel["用电"].values
                rho_t=A/np.sum(A)
                a=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[20]*num_days,[20]*num_days])
                b=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[0.01]*num_days,[0.01]*num_days])
                c=np.array([[0]*num_days,[0]*num_days,[0]*num_days,[0]*num_days,[0]*num_days])
                gen_Prange=np.array([[0,500],[0,500],[0,500],[0,500],[0,500]])/K
                gen_Qrange=np.array([[0,QQ[0]],[0,QQ[1]],[0,QQ[2]],[0,QQ[3]],[0,QQ[4]]])/K
                grid_Prange=np.array([0,500])/K
                grid_Qrange=np.array([0,df_excel[usercase].sum()])/K
                penalty_weight=1000
                for lun in range(100):
                    print("情景", ame, "总轮次", lun)
                    grid_data= {}
                    gen_data=[]
                    all_netdata = pd.DataFrame()
                    all_gendata= pd.DataFrame()
                    all_information= pd.DataFrame()
                    for tun in range(samplenum):
                        print("现货市场训练", tun)
                        netdict,gendict,information=simulate(P[tun],Q[tun],beta,pw,qtmax,rho_t,a,b,c,num_agents=num_agents, num_days=num_days,penalty_weight=penalty_weight,dt=df_excel[usercase].mean()/K,model_dir=path2)
                        all_netdata = append_market_data(all_netdata, netdict, turn=tun)
                        all_gendata = append_subject_data_to_df(all_gendata, gendict, turn=tun)
                        all_information=append_market_price_demand(all_information, information, turn=tun)
                        grid_data["Turn"+str(tun)]=netdict
                        gen_data.append(gendict)
                    all_netdata.to_excel(path+"敏感性"+str(ame)+"电网企业"+str(lun)+".xlsx")
                    all_gendata.to_excel(path+"敏感性"+str(ame)+"发电企业"+str(lun)+".xlsx")
                    all_information.to_excel(path+"敏感性"+str(ame)+"出清"+str(lun)+".xlsx")
                    gendataset = transform_raw_data(gen_data)
                    dataset = PowerDataset(gendataset)
                    loader = DataLoader(dataset, batch_size=16, shuffle=True)
                    inversnet={}
                    print("逆优化训练开始")
                    for subject in gendataset.keys():
                        genpolicy_net, genvalue_net=train_joint_icnn(subject, loader,Day=num_days,save_dir=path2)
                        inversnet[subject]=(genpolicy_net, genvalue_net)
                    gridpolicy_net, gridvalue_net, loss_record=train_grid_icnn(grid_data,num_agents,save_dir=path2)
                    inversnet["grid"]=(gridpolicy_net, gridvalue_net)
                    print("逆优化训练完成")
                    Plist=[]
                    Qlist=[]
                    MID= pd.DataFrame()
                    for tun in range(samplenum):
                        print("ADMM优化", tun)
                        result = run_admm(inversnet,gen_Prange,gen_Qrange,grid_Prange,grid_Qrange,penalty_weight,N=5, rho=0.99, max_iter=100)
                        P_T = np.array([t.item() for t in result['P_T']])
                        Q_T = np.array([t.item() for t in result['Q_T']])
                        MID= append_tensor_data_to_df(MID, result, turn=tun)
                        Plist.append(P_T)
                        Qlist.append(Q_T)
                    print("ADMM优化完成")
                    MID.to_excel(path+"敏感性"+str(ame)+"中长期"+str(lun)+".xlsx")
                    P_all = np.vstack(Plist)  # shape [3, 3]
                    Q_all = np.vstack(Qlist)  # shape [3, 3]
                    P_min =gen_Prange[:,0]
                    P_max = gen_Prange[:,1]
                    Q_min =gen_Qrange[:,0]
                    Q_max = gen_Qrange[:,1]
                    P = sample_marginal_kde(P_all, num_samples=samplenum, bandwidth=0.03, clip_min=P_min, clip_max=P_max)
                    Q = sample_marginal_kde(Q_all, num_samples=samplenum, bandwidth=0.03, clip_min=Q_min, clip_max=Q_max)








