# -*- coding: utf-8 -*-
import gfedplat as fp
import numpy as np
import torch
import time

class CoReFed(fp.Algorithm):
    def __init__(self,
                 name='CoReFed',
                 data_loader=None,
                 module=None,
                 device=None,
                 train_setting=None,
                 client_num=None,
                 client_list=None,
                 online_client_num=None,
                 client_test=None,
                 max_comm_round=0,
                 max_training_num=0,
                 epochs=1,
                 save_name=None,
                 outFunc=None,
                 write_log=True,
                 dishonest=None,
                 params=None,
                 *args,
                 **kwargs):

        if save_name is None:
            save_name = name + ' ' + module.name + ' E' + str(epochs) + ' lr' + str(train_setting['optimizer'].defaults['lr']) + ' decay' + str(train_setting['lr_decay'])
        # Call the parent class's __init__ method
        super().__init__(name, data_loader, module, device, train_setting, client_num, client_list, online_client_num, client_test=client_test, max_comm_round=max_comm_round, max_training_num=max_training_num, epochs=epochs, save_name=save_name, outFunc=outFunc, write_log=write_log, dishonest=dishonest, params=params, *args, **kwargs)
        # Define the client history recorder
        self.client_online_round_history = [None] * self.client_num 
        self.client_gradient_history = [None] * self.client_num 

        self.used_history_flag = False

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + torch.exp(-x))

    def run(self):
        while self.current_comm_round <= self.max_comm_round:
            self.lr = self.initial_lr * self.train_setting['lr_decay'] ** (self.current_comm_round - 1)
            self.update_learning_rate(self.optimizer, self.lr)

            self.train_a_round()
            self.comm_log['training_num'].append(self.current_training_num)

            if self.current_comm_round % self.test_interval == 0:
                self.test(self.result_module)
                if callable(self.outFunc):
                    self.outFunc(self)

            self.order_free_memory()
            if self.current_comm_round >= self.max_comm_round:
                break

            if self.online_client_num < self.client_num:
                choose_client_indices = list(np.random.choice(
                    self.client_num, self.online_client_num, replace=False))
                print(choose_client_indices)
                self.online_client_list = [self.client_list[i]
                                           for i in choose_client_indices]
            self.current_comm_round += 1

    def contrastive_loss(self, client_embeddings, global_embedding, temperature=None):
        temperature = self.params.get('contrastive_temperature', 0.07) if temperature is None else temperature
        temperature = max(float(temperature), 1e-5)
        eps = 1e-8

        z = client_embeddings / (torch.norm(client_embeddings, dim=1, keepdim=True) + eps)
        zg = global_embedding / (torch.norm(global_embedding) + eps)

        positive_logits = torch.matmul(z, zg) / temperature
        client_logits = torch.matmul(z, z.T) / temperature
        client_logits = client_logits.masked_fill(
            torch.eye(z.size(0), dtype=torch.bool, device=z.device), -1e9)
        denominator = torch.exp(positive_logits) + torch.exp(client_logits).sum(dim=1)
        loss = -torch.log(torch.exp(positive_logits) / (denominator + eps) + eps)
        return loss.mean()

    def _sliding_window(self):
        participated = [item for item in self.client_online_round_history if item is not None]
        if len(participated) > self.online_client_num:
            return max(1, int(len(participated) / self.online_client_num))
        return 1

    def _participation_frequency(self, client_id, tau):
        if not hasattr(self, 'online_client_ids_history'):
            return 0.0
        start_round = self.current_comm_round - tau + 1
        count = 0
        for round_id, client_ids in self.online_client_ids_history:
            if start_round <= round_id <= self.current_comm_round and client_id in client_ids:
                count += 1
        return count / tau

    def _extract_embedding(self, module, client):
        module.model.eval()
        embeddings = []
        with torch.no_grad():
            for batch_x, _ in client.local_training_data:
                batch_x = fp.Module.change_data_device(batch_x, self.device)
                embedding = module.model(batch_x, return_embedding=True)
                if embedding.dim() > 1:
                    embedding = embedding.mean(dim=0)
                embeddings.append(embedding)
        if len(embeddings) == 0:
            return None
        return torch.stack(embeddings).mean(dim=0)

    def _cal_distance_metrics(self, m_locals):
        eps = 1e-8
        global_vec = self.module.span_model_params_to_vec().detach()
        dcosine = []
        dmanhattan = []
        for m_local in m_locals:
            local_vec = m_local.span_model_params_to_vec().detach()
            cosine = torch.dot(local_vec, global_vec) / (
                torch.norm(local_vec) * torch.norm(global_vec) + eps)
            cosine = torch.clamp(cosine, -1.0, 1.0)
            dcosine.append(float(torch.arccos(cosine)))
            dmanhattan.append(float(torch.sum(torch.abs(local_vec - global_vec))))
        self.last_round_distance_metrics = {
            'dcosine_mean': float(np.mean(dcosine)) if dcosine else None,
            'dmanhattan_mean': float(np.mean(dmanhattan)) if dmanhattan else None,
        }

    def weight_aggregate_fairness(self, gradient_by_client, rho_by_client):
        eps = 1e-8
        k = float(self.params.get('fairness_scaling_k', 2.0))
        gamma = float(self.params.get('fairness_gamma', self.params.get('fairness_exponent_tau', 0.5)))
        tau = self._sliding_window()

        candidate_ids = set(gradient_by_client)
        for client_id, last_round in enumerate(self.client_online_round_history):
            if last_round is not None and self.current_comm_round - last_round <= tau:
                if self.client_gradient_history[client_id] is not None:
                    candidate_ids.add(client_id)

        candidate_ids = sorted(candidate_ids)
        raw_weights = []
        gradients = []
        for client_id in candidate_ids:
            gradient = gradient_by_client.get(client_id)
            if gradient is None:
                gradient = self.client_gradient_history[client_id]
            if gradient is None:
                continue
            rho = rho_by_client.get(client_id, getattr(self, 'client_rho_history', {}).get(client_id, 0.0))
            fi = max(self._participation_frequency(client_id, tau), eps)
            raw_weight = ((1.0 / fi) ** gamma) * self.sigmoid(
                torch.tensor(k * rho, dtype=torch.float32, device=self.device))
            raw_weights.append(raw_weight)
            gradients.append(gradient)

        if len(gradients) == 0:
            return

        weights = torch.stack(raw_weights)
        weights = weights / torch.sum(weights)
        gradient_mat = torch.stack(gradients)
        update_gradient = weights @ gradient_mat
        current_params = self.module.span_model_params_to_vec()
        self.module.reshape_vec_to_model_params(current_params - self.lr * update_gradient)

    def train_a_round(self):
        com_time_start = time.time()
        old_model_vec = self.module.span_model_params_to_vec().detach()

        m_locals, l_locals = super().train()
        com_time_end = time.time()
        cal_time_start = time.time()

        online_client_ids = [client.id for client in self.online_client_list]
        if not hasattr(self, 'online_client_ids_history'):
            self.online_client_ids_history = []
        if not hasattr(self, 'client_rho_history'):
            self.client_rho_history = {}
        self.online_client_ids_history.append((self.current_comm_round, set(online_client_ids)))

        embeddings = []
        embedding_client_ids = []
        for client, m_local in zip(self.online_client_list, m_locals):
            embedding = self._extract_embedding(m_local, client)
            if embedding is not None:
                embeddings.append(embedding)
                embedding_client_ids.append(client.id)

        rho_by_client = {}
        if embeddings:
            client_embeddings = torch.stack(embeddings)
            global_embedding = client_embeddings.mean(dim=0)
            contrastive = self.contrastive_loss(client_embeddings, global_embedding)
            self.last_contrastive_loss = float(contrastive.detach().cpu())

            eps = 1e-8
            z = client_embeddings / (torch.norm(client_embeddings, dim=1, keepdim=True) + eps)
            zg = global_embedding / (torch.norm(global_embedding) + eps)
            alignment_scores = torch.matmul(z, zg)
            beta = float(self.params.get('distillation_beta', 0.5))
            refined_embeddings = client_embeddings + beta * (
                alignment_scores.unsqueeze(1) * global_embedding.unsqueeze(0) - client_embeddings)
            refined_norm = refined_embeddings / (torch.norm(refined_embeddings, dim=1, keepdim=True) + eps)
            rho = torch.matmul(refined_norm, zg)
            for client_id, value in zip(embedding_client_ids, rho):
                rho_by_client[client_id] = float(value.detach().cpu())
                self.client_rho_history[client_id] = rho_by_client[client_id]
        else:
            self.last_contrastive_loss = None

        gradient_by_client = {}
        for client, m_local in zip(self.online_client_list, m_locals):
            local_vec = m_local.span_model_params_to_vec().detach()
            gradient_by_client[client.id] = (old_model_vec - local_vec) / max(self.lr, 1e-12)

        self.weight_aggregate_fairness(gradient_by_client, rho_by_client)
        self._cal_distance_metrics(m_locals)

        for client_id, gradient in gradient_by_client.items():
            self.client_online_round_history[client_id] = self.current_comm_round
            self.client_gradient_history[client_id] = gradient.detach().clone()

        batch_num = np.mean(self.get_clinet_attr('training_batch_num'))
        self.current_training_num += self.epochs * batch_num

        self.communication_time += com_time_end - com_time_start
        self.computation_time += time.time() - cal_time_start

        return m_locals, l_locals
